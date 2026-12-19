"""Regression checks for paper inputs and honest inference status."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from features import update_temporal
from packet_input import Pairer, records_from_pcap
from pipeline import DNSRecord, DetectionPipeline


class RuntimeWorkflowTests(unittest.TestCase):
    def detector(self):
        with patch('classifiers.models_exist', return_value=False):
            return DetectionPipeline(use_lstm=False)

    def test_replay_uses_observed_time(self):
        state = {}
        for i in range(12):
            score = update_temporal('source', i * 61, state)
        self.assertEqual(score, 0)
        self.assertEqual(len(state['source']['timestamps']), 1)
        with self.assertRaises(ValueError):
            update_temporal('source', 0, state)

    def test_domain_lists_do_not_invent_temporal_behavior(self):
        pipeline = self.detector()
        for i in range(25):
            result = pipeline.process_query(DNSRecord(domain=f'query{i}.example.org'))
            self.assertEqual(result.features['f6_temporal_score'], 0)

    def test_pcap_pairs_response_and_preserves_query_time(self):
        from scapy.all import IP, UDP, DNS, DNSQR, DNSRR, wrpcap
        query = IP(src='192.0.2.10', dst='192.0.2.53') / UDP(sport=12000, dport=53) / DNS(id=7, qd=DNSQR(qname='x.example.org'))
        response = IP(src='192.0.2.53', dst='192.0.2.10') / UDP(sport=53, dport=12000) / DNS(id=7, qr=1, qd=DNSQR(qname='x.example.org'), an=DNSRR(rrname='x.example.org', rdata='192.0.2.1'))
        query.time, response.time = 1000, 1000.1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.pcap'
            wrpcap(str(path), [query, response])
            records = list(records_from_pcap(str(path)))
            from validate_pcap import load_labels, validate_capture
            self.assertIsNone(validate_capture(path, self.detector())['classification'])
            labels_path = Path(folder) / 'labels.csv'
            labels_path.write_text('query_index,domain,label,cohort\n0,x.example.org,0,cdn\n', encoding='utf-8')
            labels = load_labels(labels_path)
            report = validate_capture(path, self.detector(), labels)
            self.assertEqual(report['unpaired_queries'], 0)
            self.assertEqual(report['classification']['tn'], 1)
            self.assertIsNone(report['classification']['recall_pct'])
            self.assertEqual(report['benign_cdn']['queries'], 1)
            self.assertEqual(report['benign_cdn']['false_positives'], 0)
            with self.assertRaisesRegex(ValueError, 'beyond'):
                validate_capture(path, self.detector(), {1: ('x.example.org', 0, '')})
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_capture(path, self.detector(), {0: ('other.example.org', 0, '')})
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record.timestamp, 1000)
        self.assertEqual(record.response_len, len(bytes(response[DNS])))
        self.assertEqual(record.query_len, len(bytes(query[DNS])))
        result = self.detector().process_query(record)
        self.assertAlmostEqual(result.features['f7_response_ratio'], record.response_len / record.query_len, places=4)

    def test_late_response_does_not_pair_expired_query(self):
        from scapy.all import IP, UDP, DNS, DNSQR
        q = IP(src='192.0.2.1', dst='192.0.2.53') / UDP(sport=1234, dport=53) / DNS(id=1, qd=DNSQR(qname='example.org'))
        r = IP(src='192.0.2.53', dst='192.0.2.1') / UDP(sport=53, dport=1234) / DNS(id=1, qr=1, qd=DNSQR(qname='example.org'))
        q.time, r.time = 10, 20
        pairer = Pairer()
        self.assertEqual(pairer.add(q), [])
        records = pairer.add(r)
        self.assertEqual(records[0].response_len, 0)

    def test_prefilter_does_not_report_model_predictions(self):
        pipeline = self.detector()
        pipeline._rf = object()
        result = pipeline.process_query(DNSRecord(domain='mail.example.org'))
        self.assertEqual(result.inference_mode, 'rule-prefilter')
        self.assertEqual((result.p_rf, result.p_lstm), (0, 0))

    def test_sequence_observes_prefiltered_queries_and_is_isolated(self):
        pipeline = self.detector()
        pipeline.use_lstm = True
        pipeline._lstm = object()
        pipeline._rf = object()
        pipeline._scaler = object()
        def predict(model, scaler, fv, source, buffers):
            buffers[source].append([fv[i] for i in (0, 1, 4, 5)])
            return 0.8 if len(buffers[source]) >= 20 else 0.0
        with patch('classifiers.rf_predict_proba', return_value=0.9), patch('classifiers.lstm_predict_realtime', side_effect=predict):
            first = pipeline.process_query(DNSRecord(domain='9' * 55 + '.example.org'))
            self.assertIn('warming up', first.inference_mode)
            self.assertEqual(first.p_lstm, 0)
            self.assertEqual(first.fused_score, 0.9)
            for _ in range(18):
                pipeline.process_query(DNSRecord(domain='mail.example.org'))
            last = pipeline.process_query(DNSRecord(domain='9' * 55 + '.example.org'))
            self.assertEqual(last.inference_mode, 'RF+LSTM fusion')
            self.assertEqual(last.fused_score, 0.86)
        self.assertEqual(self.detector()._sequence_buffers, {})

    def test_event_log_records_every_risk_branch(self):
        from event_store import EventStore, recent_events
        pipeline = self.detector()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.jsonl'
            store = EventStore(path)
            for name in ['google.com', 'mail.example.org', '9'*55+'.example.org']:
                store.write(pipeline.process_query(DNSRecord(domain=name)))
            events = recent_events(path)
            self.assertEqual(len(events), 3)
            self.assertEqual(events[0]['inference_mode'], 'whitelist')
            for handler in list(store.logger.handlers):
                handler.close()
                store.logger.removeHandler(handler)

    def test_dashboard_analyzes_a_list_and_filters_saved_findings(self):
        from streamlit.testing.v1 import AppTest

        with (patch('classifiers.models_exist', return_value=False),
              patch('classifiers.lstm_exists', return_value=False),
              patch('event_store.recent_events', return_value=[]),
              patch('event_store.EventStore.write') as write_event):
            app = AppTest.from_file(str(Path(__file__).with_name('dashboard.py')), default_timeout=15).run()
            next(button for button in app.button if button.label == 'Analyze traffic').click().run()
            self.assertEqual(app.radio(key='page').value, 'Analyze traffic')
            self.assertEqual(app.title[0].value, 'Analyze traffic')
            next(radio for radio in app.radio if radio.label == 'Input source').set_value('Domain list').run()
            app.text_area[0].set_value('mail.example.org\nwww.google.com')
            next(button for button in app.button if button.label == 'Analyze list').click().run()
            self.assertEqual(write_event.call_count, 2)
            self.assertEqual(len(app.dataframe[0].value), 2)

            app.radio(key='page').set_value('Findings').run()
            app.text_input[0].set_value('GOOGLE').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value['Domain'].tolist(), ['www.google.com'])
            self.assertEqual(app.dataframe[0].value['Verdict'].tolist(), ['Trusted domain'])

    def test_monitor_starts_only_one_capture_and_stops_it(self):
        from live_monitor import LiveMonitor

        started = Event()

        def run_capture(*, local_only, stop_event, on_started, **kwargs):
            self.assertTrue(local_only)
            on_started()
            started.set()
            if not stop_event.wait(3):
                raise TimeoutError('Monitor did not signal the capture thread to stop.')

        with (patch('live_monitor.DetectionPipeline') as pipeline,
              patch('live_monitor.EventStore')):
            capture = pipeline.return_value.process_live
            capture.side_effect = run_capture
            monitor = LiveMonitor()
            monitor.start(None, .75, False)
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(monitor.status(), ('Monitoring', None))
                monitor.start(None, .75, False)
                self.assertEqual(capture.call_count, 1)
            finally:
                monitor.stop()
                monitor._thread.join(3)
            self.assertEqual(monitor.status(), ('Stopped', None))

    def test_live_log_excludes_offline_analysis(self):
        from event_store import EventStore, recent_events

        detector = self.detector()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.jsonl'
            store = EventStore(path)
            try:
                store.write(detector.process_query(DNSRecord('live.example.org')), origin='live')
                store.write(detector.process_query(DNSRecord('offline.example.org')))
                self.assertEqual([e['domain'] for e in recent_events(path, limit=1, origin='live')],
                                 ['live.example.org'])
            finally:
                for handler in list(store.logger.handlers):
                    handler.close()
                    store.logger.removeHandler(handler)

    def test_local_capture_emits_only_queries_from_adapter_addresses(self):
        from scapy.all import DNS, DNSQR, IP, UDP
        from packet_input import capture_records

        local, other = '192.0.2.10', '192.0.2.20'
        adapter = SimpleNamespace(ips={4: [local]})
        packets = [IP(src=source, dst='192.0.2.53') / UDP(sport=12000, dport=53)
                   / DNS(qd=DNSQR(qname='example.org')) for source in (local, other)]

        def sniff(*, prn, **kwargs):
            for packet in packets:
                prn(packet)

        records = []
        with (patch('scapy.all.conf') as config,
              patch('scapy.interfaces.resolve_iface', return_value=adapter),
              patch('scapy.all.sniff', side_effect=sniff)):
            config.use_pcap = True
            capture_records(records.append, packet_count=2, local_only=True)
        config.L2listen.assert_called_once_with(iface=adapter, filter='port 53', promisc=False)
        self.assertEqual([record.src_ip for record in records], [local])


if __name__ == '__main__':
    unittest.main()
