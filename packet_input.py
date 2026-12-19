"""Passive DNS ingestion. Pair using transport, endpoints, ID and question."""
from collections import deque
from pipeline import DNSRecord


def packet_parts(packet):
    from scapy.all import DNS, DNSQR, IP, IPv6, UDP, TCP
    if not packet.haslayer(DNS) or not packet.haslayer(DNSQR):
        return None
    network = packet.getlayer(IP) or packet.getlayer(IPv6)
    transport = packet.getlayer(UDP) or packet.getlayer(TCP)
    if network is None or transport is None:
        return None
    dns = packet[DNS]
    domain = packet[DNSQR].qname.decode(errors='replace').rstrip('.')
    src, dst = (network.src, transport.sport), (network.dst, transport.dport)
    key = (transport.name, dst if dns.qr else src, src if dns.qr else dst,
           int(dns.id), domain.lower(), int(packet[DNSQR].qtype))
    record = None
    if not dns.qr:
        record = DNSRecord(domain=domain, src_ip=network.src, dst_ip=network.dst,
                           query_type=str(packet[DNSQR].qtype), timestamp=float(packet.time),
                           query_len=len(bytes(dns)), has_timing=True)
    return key, bool(dns.qr), len(bytes(dns)), record


class Pairer:
    def __init__(self, timeout=5.0):
        self.timeout = timeout
        self.pending = deque()
        self.by_key = {}

    def add(self, packet):
        parts = packet_parts(packet)
        if parts is None:
            return []
        ready = self.flush(float(packet.time))
        key, response, size, record = parts
        if response:
            queue = self.by_key.get(key)
            if queue:
                item = queue.popleft()
                item[1].response_len = size
                item[2] = True
                if not queue:
                    del self.by_key[key]
        else:
            item = [key, record, False]
            self.pending.append(item)
            self.by_key.setdefault(key, deque()).append(item)
        return ready + self.flush(float(packet.time))

    def flush(self, now=float('inf')):
        ready = []
        while self.pending and (self.pending[0][2] or now - self.pending[0][1].timestamp >= self.timeout):
            key, record, complete = self.pending.popleft()
            if not complete:
                queue = self.by_key.get(key)
                if queue:
                    queue.popleft()
                    if not queue:
                        del self.by_key[key]
            ready.append(record)
        return ready


def records_from_pcap(path):
    from scapy.all import PcapReader
    pairer = Pairer()
    with PcapReader(path) as packets:
        for packet in packets:
            yield from pairer.add(packet)
    yield from pairer.flush()


def capture_records(emit, interface=None, filter_str='port 53', packet_count=0,
                    duration=None, *, stop_event=None, on_started=None, local_only=False):
    import os
    import time
    from scapy.all import conf, sniff
    from scapy.interfaces import resolve_iface

    if stop_event is not None and stop_event.is_set():
        return 0
    if os.name == 'nt' and local_only and not conf.use_pcap:
        raise RuntimeError('Npcap is required for Windows DNS monitoring.')
    socket_options = {'iface': interface, 'filter': filter_str}
    local_addresses = None
    if local_only:
        adapter = resolve_iface(interface or conf.iface)
        local_addresses = {address.split('%', 1)[0] for addresses in adapter.ips.values()
                           for address in addresses if address not in ('0.0.0.0', '::')}
        if not local_addresses:
            raise RuntimeError('The selected adapter has no local IP address. Choose an active adapter.')
        socket_options.update(iface=adapter, promisc=False)

    pairer = Pairer()
    observed = 0
    def handle(packet):
        nonlocal observed
        observed += 1
        for record in pairer.add(packet):
            emit_local(record)

    def emit_local(record):
        if local_addresses is None or record.src_ip.split('%', 1)[0] in local_addresses:
            emit(record)

    try:
        # Keep a single capture socket open across flush intervals.
        with conf.L2listen(**socket_options) as socket:
            if on_started is not None:
                on_started()
            deadline = time.monotonic() + duration if duration is not None else float('inf')
            while packet_count == 0 or observed < packet_count:
                if stop_event is not None and stop_event.is_set():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                sniff(opened_socket=socket, prn=handle, store=False,
                      timeout=min(0.5, remaining),
                      count=packet_count-observed if packet_count else 0)
                for record in pairer.flush(time.time()):
                    emit_local(record)
    finally:
        for record in pairer.flush():
            emit_local(record)
    return observed
