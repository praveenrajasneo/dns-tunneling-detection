"""Ordered workflow for the paper's CDN-aware RF/LSTM detection pipeline."""
from dataclasses import asdict
from pathlib import Path
import json
import tempfile

import pandas as pd
import streamlit as st

from classifiers import load_meta, models_exist, lstm_exists
from event_store import EventStore, recent_events
from features import FEATURE_NAMES
from pipeline import DetectionPipeline, DNSRecord

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='DNS Tunnel Observatory', page_icon='◈', layout='wide')
st.markdown('''<style>
.block-container {max-width:1440px;padding-top:2.2rem;padding-bottom:3rem}
h1 {letter-spacing:-1.4px;font-weight:750!important}
h2,h3 {letter-spacing:-.5px}
[data-testid="stSidebar"] {border-right:1px solid #24334a}
[data-testid="stMetric"] {background:#111d30;border:1px solid #26364c;border-radius:12px;padding:18px}
[data-testid="stMetricLabel"] {color:#9cabc2}
.eyebrow {color:#49dcb1;font-size:12px;font-weight:700;letter-spacing:2px;margin-bottom:12px}
.lead {color:#a7b7cd;font-size:17px;max-width:800px;margin-bottom:24px}
.stage {border:1px solid #293b53;border-radius:12px;padding:16px;min-height:108px;background:#111d30}
.stage small {color:#49dcb1;font-weight:700;letter-spacing:1px}
.stage b {display:block;margin:6px 0;color:#e4ecf6;font-size:15px}
.stage span {font-size:12px;color:#98aac4}
</style>''', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('## ◈ DNS Observatory')
    st.caption('CDN-aware hybrid detection')
    st.divider()
    page = st.radio('Workspace', ['Overview', '01 · Setup', '02 · Analyze traffic',
                                 '03 · Live monitor', '04 · Findings', '05 · Research evidence'],
                    label_visibility='collapsed', key='page')
    st.divider()
    st.caption('DETECTION SETTINGS')
    threshold = st.slider('High-risk threshold', 0.50, 0.95, 0.75, 0.05)
    use_lstm = st.toggle('Enable LSTM', value=True)
    st.caption('Fusion weights: RF 0.6 · LSTM 0.4')
    st.caption('Rule escalation: 2 of 7 conditions')
    st.divider()
    st.caption('Local workspace · CPU inference')


def new_pipeline():
    return DetectionPipeline(fusion_threshold=threshold, use_lstm=use_lstm)


def persist(results):
    store = EventStore()
    for result in results:
        store.write(result)
    st.session_state['results'] = [asdict(r) for r in results]


def metrics(events):
    cols = st.columns(4)
    cols[0].metric('Queries reviewed', len(events))
    cols[1].metric('High risk', sum(e['label'] == 'HIGH RISK' for e in events))
    cols[2].metric('Needs review', sum(e['label'] == 'MEDIUM RISK' for e in events))
    cols[3].metric('CDN / trusted bypass', sum(e.get('whitelisted', False) for e in events))


def stage_cards():
    stages = [('01', 'CDN whitelist', 'Trusted domain bypass'), ('02', 'Seven features', 'Lexical + temporal + response'),
              ('03', 'Rule screening', 'Escalate at ≥ 2 conditions'), ('04', 'RF + LSTM', '150 trees · 20-query context'),
              ('05', 'Weighted fusion', '0.6 RF + 0.4 LSTM')]
    for col, (number, title, desc) in zip(st.columns(5), stages):
        col.markdown(f'<div class="stage"><small>STAGE {number}</small><b>{title}</b><span>{desc}</span></div>',
                     unsafe_allow_html=True)


def navigate_analysis():
    st.session_state['page'] = '02 · Analyze traffic'


st.markdown('<div class="eyebrow">DNS SECURITY / TRAFFIC INTELLIGENCE</div>', unsafe_allow_html=True)

if page == 'Overview':
    st.title('See the signal in your DNS traffic.')
    st.markdown('<p class="lead">Inspect suspicious names, follow the evidence through each detection stage, '
                'and review the queries that need attention.</p>', unsafe_allow_html=True)
    events = st.session_state.get('results', recent_events())
    metrics(events)
    st.subheader('One pipeline. Five transparent stages.')
    stage_cards()
    left, right = st.columns([1.5, 1], gap='large')
    with left:
        st.subheader('Start an investigation')
        st.write('01 Set up your environment and models. 02 Analyze a query, CSV or packet capture. '
                 '03 Follow live observations. 04 Inspect and export findings.')
        st.button('Analyze traffic', type='primary', on_click=navigate_analysis)
        if events:
            st.dataframe(pd.json_normalize(events)[['domain', 'label', 'fused_score', 'inference_mode']].tail(8),
                         hide_index=True, width='stretch')
        else:
            st.info('No observations yet. Analyze local traffic to populate this workspace.')
    with right:
        st.subheader('Model readiness')
        st.write('Random Forest: ' + ('available' if models_exist() else 'training required'))
        st.write('LSTM artifact: ' + ('available' if lstm_exists() else 'training required'))
        st.caption('Artifact presence does not guarantee compatibility. Results report the mode actually used.')
        st.caption('Paper benchmark: 99.80% accuracy / 0.17% FPR on 6,000 capture-held-out windows using '
                   '12 numeric features. This is separate from the seven-feature runtime.')

elif page == '01 · Setup':
    st.title('A clear path from install to analysis.')
    st.caption('Run these commands from the project directory. Full mode includes TensorFlow for LSTM.')
    st.subheader('01 / Install')
    st.code('.\\setup.ps1', language='powershell')
    st.caption('Python 3.10–3.12. Creates .venv, installs dependencies, checks readiness and opens the dashboard.')
    st.subheader('02 / Train the seven-feature models')
    st.code('.\\.venv\\Scripts\\python.exe train.py --dataset data\\training.csv', language='powershell')
    st.info('Use labeled records containing the seven exact feature columns below. Capture timestamps and paired '
            'DNS messages are required to derive temporal and response features accurately.')
    st.code(', '.join(FEATURE_NAMES) + ', label')
    with st.expander('Synthetic demonstration / reduced mode'):
        st.code('.\\.venv\\Scripts\\python.exe train.py', language='powershell')
        st.caption('Without --dataset, training generates synthetic examples. These scores do not measure real traffic performance.')
        st.code('.\\setup.ps1 -RFOnly\n.\\.venv\\Scripts\\python.exe train.py --skip-lstm', language='powershell')
        st.caption('RF-only mode does not implement dual-classifier fusion. Results identify this mode explicitly.')
    st.subheader('03 / Launch again')
    st.code('.\\launch.ps1\n.\\launch.ps1 -Check', language='powershell')
    st.subheader('Current model provenance')
    meta = load_meta()
    if meta:
        st.json(meta)
        st.caption('Metadata is shown as recorded; its dataset name alone does not verify training provenance.')
    else:
        st.info('No trained model metadata is installed.')

elif page == '02 · Analyze traffic':
    st.title('Inspect traffic. Understand the decision.')
    st.caption('Each analysis starts with fresh temporal and sequence state. Results are written to rotating local JSON logs.')
    mode = st.radio('Input source', ['Single query', 'CSV / PCAP', 'Domain list'], horizontal=True)
    if mode == 'Single query':
        with st.form('single'):
            domain = st.text_input('DNS query', placeholder='service.example.org')
            c1, c2 = st.columns(2)
            src = c1.text_input('Source IP', '192.0.2.10')
            response = c2.number_input('DNS response size (bytes; 0 if unavailable)', 0, 65535, 0)
            query_size = st.number_input('DNS query size (bytes; 0 if unavailable)', 0, 65535, 0)
            submitted = st.form_submit_button('Analyze query', type='primary')
        st.caption('A single name has no temporal history. If query size is unknown, the response ratio uses FQDN length '
                   'as an approximation. LSTM requires 20 observations from a source.')
        if submitted:
            if not domain.strip():
                st.error('Enter a DNS query.')
            else:
                try:
                    with st.spinner('Running detection stages…'):
                        persist([new_pipeline().process_query(DNSRecord(domain=domain.strip(), src_ip=src,
                                response_len=int(response), query_len=int(query_size) or None))])
                except Exception as exc:
                    st.error(f'Analysis could not finish: {exc}')
    elif mode == 'CSV / PCAP':
        upload = st.file_uploader('Select a local capture or query CSV', type=['csv', 'pcap', 'pcapng'])
        st.caption('CSV: domain required; optional src_ip, timestamp (Unix seconds), response_len, query_len. '
                   'Supply timestamp and source for temporal scoring. Keep each source in time order.')
        st.download_button('Download CSV template',
                           'domain,src_ip,timestamp,response_len,query_len\nwww.example.org,192.0.2.10,1797200000,100,33\n',
                           'queries-template.csv', 'text/csv')
        if st.button('Analyze file', type='primary', disabled=upload is None):
            path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as file:
                    file.write(upload.getvalue())
                    path = Path(file.name)
                with st.spinner('Pairing DNS messages and analyzing queries…'):
                    detector = new_pipeline()
                    results = detector.process_csv(str(path)) if path.suffix.lower() == '.csv' else detector.process_pcap(str(path))
                    persist(results)
                if not results:
                    st.info('The file contains no supported DNS queries.')
            except Exception as exc:
                st.error(f'File analysis could not finish: {exc}')
            finally:
                if path:
                    path.unlink(missing_ok=True)
    else:
        domains = st.text_area('One query per line', height=180, placeholder='www.example.org\napi.example.net')
        st.caption('Domain lists have no timing or paired responses. Both unavailable features are zero.')
        if st.button('Analyze list', type='primary', disabled=not domains.strip()):
            try:
                with st.spinner('Analyzing query list…'):
                    detector = new_pipeline()
                    persist([detector.process_query(DNSRecord(domain=d.strip())) for d in domains.splitlines() if d.strip()])
            except Exception as exc:
                st.error(f'List analysis could not finish: {exc}')
    events = st.session_state.get('results', [])
    if events:
        st.divider()
        metrics(events)
        st.subheader('Decision detail')
        selected = st.selectbox('Observation', range(len(events)), format_func=lambda i: f"{i+1}. {events[i]['domain']}")
        event = events[selected]
        st.write(f"**{event['label']}** · Score {event['fused_score']:.4f} · {event['inference_mode']}")
        st.caption('BENIGN means whitelist bypass. Scores are model or rule outputs, rather than verified likelihoods of compromise.')
        cols = st.columns(3)
        cols[0].metric('Rules triggered', f"{event['rule_score']} / 7")
        cols[1].metric('RF probability', f"{event['p_rf']:.4f}" if event['inference_mode'].startswith('RF') else 'Not evaluated')
        cols[2].metric('LSTM probability', f"{event['p_lstm']:.4f}" if event['inference_mode'] == 'RF+LSTM fusion' else 'Not evaluated')
        if event['rule_reasons']:
            st.write('Triggered rules: ' + '; '.join(event['rule_reasons']))
        if event['features']:
            st.dataframe(pd.DataFrame(event['features'].items(), columns=['Feature', 'Value']), hide_index=True,
                         width='stretch')

elif page == '03 · Live monitor':
    st.title('Follow DNS observations as they arrive.')
    st.write('Start passive collection in a project terminal. The dashboard refreshes local events every 500 ms.')
    st.code('.\\.venv\\Scripts\\python.exe app.py monitor\n'
            '# Optional: --interface "Wi-Fi" --count 100', language='powershell')
    st.caption('Windows capture requires Npcap and permission to access the interface. Ctrl+C stops collection. '
               'Unanswered queries have a five-second pairing timeout. Queries retain their original timestamp.')
    @st.fragment(run_every=0.5)
    def live_view():
        events = recent_events()
        metrics(events)
        if events:
            st.dataframe(pd.json_normalize(events)[['domain', 'src_ip', 'label', 'fused_score', 'inference_mode']].tail(50),
                         hide_index=True, width='stretch')
        else:
            st.info('Waiting for local observations. No traffic has been logged.')
    live_view()

elif page == '04 · Findings':
    st.title('Review, prioritize, export.')
    source = st.radio('Findings source', ['Current analysis', 'Recent log'], horizontal=True)
    events = st.session_state.get('results', []) if source == 'Current analysis' else recent_events()
    if not events:
        st.info('Analyze traffic or start a capture to create findings.')
    else:
        metrics(events)
        labels = st.multiselect('Risk labels', ['HIGH RISK', 'MEDIUM RISK', 'LOW RISK', 'BENIGN'],
                                default=['HIGH RISK', 'MEDIUM RISK', 'LOW RISK', 'BENIGN'])
        search = st.text_input('Find a domain or source IP')
        selected = [e for e in events if e['label'] in labels and
                    (search.lower() in e['domain'].lower() or search in e['src_ip'])]
        df = pd.json_normalize(selected)
        if selected:
            st.dataframe(df.sort_values('fused_score', ascending=False), hide_index=True, width='stretch')
            left, right = st.columns(2)
            left.bar_chart(pd.Series([e['label'] for e in selected]).value_counts(), color='#49dcb1')
            right.bar_chart(pd.Series([e['inference_mode'] for e in selected]).value_counts(), color='#719dfa')
        else:
            st.info('No observations match the current filters.')
        st.download_button('Export filtered CSV', df.to_csv(index=False), 'dns-findings.csv', 'text/csv')
        st.download_button('Export filtered JSON', json.dumps(selected, indent=2), 'dns-findings.json', 'application/json')
        st.caption('Recent log view contains the last 500 events. Rotating JSON logs are stored under logs/.')

else:
    st.title('Research evidence')
    st.write('The deployed pipeline uses seven features. The captured-data benchmark uses 12 supplied numeric features '
             'and archive-category labels; it does not evaluate the full whitelist, rules or response-pairing stages.')
    stage_cards()
    experiments = [('Captured data · five held-out capture folds', 'real_validation/pooled_results.csv'),
                   ('Synthetic · seven-feature demonstration', 'paper_experiment/measured_results.csv'),
                   ('Exploratory · matched context / calibration', 'calibrated_validation/pooled_results.csv')]
    for title, relative in experiments:
        st.subheader(title)
        path = ROOT / 'output' / relative
        if path.exists():
            data = pd.read_csv(path)
            st.dataframe(data, hide_index=True, width='stretch')
            st.download_button('Download measurements', data.to_csv(index=False), path.name,
                               'text/csv', key=relative)
            if relative == 'real_validation/pooled_results.csv':
                fusion = data[data.method.eq('RF+LSTM fusion')]
                if not fusion.empty:
                    row = fusion.iloc[0]
                    st.caption(f"{int(row.n):,} held-out 20-row windows. Fusion produced {int(row.fp)} false positives "
                               f"among {int(row.tn + row.fp):,} benign windows and {int(row.fn)} false negatives "
                               f"among {int(row.tp + row.fn):,} attack-category windows.")
        else:
            st.info('No measured artifact is installed for this experiment.')
    with st.expander('Validation scope'):
        st.write('Repeated feature patterns and archive-category labels limit conclusions about deployment. '
                 'The paper reports supplementary PCAP, CDN and passive live observations from the seven-feature prototype.')
    st.code('python validate_real.py --archives-dir PATH_TO_ARCHIVES\npython report_validation.py\n'
            'python validate_pcap.py --pcap capture.pcap\n'
            'python paper_experiment.py --synthetic\npython report_synthetic.py', language='bash')
