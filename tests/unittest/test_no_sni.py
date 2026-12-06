import asyncio
import ssl
from contextlib import AsyncExitStack, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
import trustme

from curl_cffi import CurlHttpVersion, CurlOpt, requests
from curl_cffi.requests.exceptions import ImpersonateError, SSLError

HOST = "curl-sni.test"
FIREFOX155_ORDER = (
    0,
    23,
    65281,
    10,
    11,
    35,
    16,
    5,
    34,
    18,
    51,
    43,
    13,
    45,
    28,
    27,
    65037,
)


def client_hello_extensions(hello):
    assert hello[0] == 1 and int.from_bytes(hello[1:4], "big") == len(hello) - 4
    pos = 4 + 2 + 32  # handshake header, legacy version, random
    for width in (1, 2, 1):  # session ID, cipher suites, compression methods
        pos += width + int.from_bytes(hello[pos : pos + width], "big")
    assert int.from_bytes(hello[pos : pos + 2], "big") == len(hello) - pos - 2
    pos += 2
    extensions = {}
    while pos < len(hello):
        ext_id = int.from_bytes(hello[pos : pos + 2], "big")
        size = int.from_bytes(hello[pos + 2 : pos + 4], "big")
        assert ext_id not in extensions and pos + 4 + size <= len(hello)
        pos += 4
        extensions[ext_id] = hello[pos : pos + size]
        pos += size
    return extensions


@pytest.fixture
def ca(tmp_path):
    ca = trustme.CA()
    cafile = tmp_path / "ca.pem"
    ca.cert_pem.write_to_path(cafile)
    return ca, str(cafile)


def resolve(port):
    return {CurlOpt.RESOLVE: [f"{HOST}:{port}:127.0.0.1"]}


class KeepAliveHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self):
        with suppress(BrokenPipeError, ConnectionResetError, ssl.SSLEOFError):
            super().handle()

    def do_GET(self):
        body = self.headers["Host"].encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@contextmanager
def tls_listener(cert):
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    cert.configure_cert(tls)
    hellos = {}

    def read_hello(sock, direction, _version, content_type, message_type, message):
        if direction == "read" and content_type == 22 and message_type == 1:
            hellos[sock.getpeername()[1]] = client_hello_extensions(message)

    tls._msg_callback = read_hello
    with ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler) as server:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield server.server_port, hellos
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("session_type", [requests.Session, requests.AsyncSession])
@pytest.mark.parametrize("session_options", [{}, {"no_sni": True}])
@pytest.mark.asyncio
async def test_no_sni_separates_keep_alive_connections(
    ca, session_type, session_options
):
    authority, cafile = ca
    with tls_listener(authority.issue_cert(HOST)) as (port, hellos):
        url = f"https://{HOST}:{port}/"
        async with AsyncExitStack() as stack:
            session = session_type(
                impersonate="firefox",
                http_version="v1",
                verify=cafile,
                curl_options=resolve(port),
                timeout=3,
                **session_options,
            )
            if isinstance(session, requests.AsyncSession):
                await stack.enter_async_context(session)
            else:
                stack.enter_context(session)
            default = session_options.get("no_sni", False)
            ports = {}
            for request_options in (
                {},
                {"no_sni": not default},
                {"no_sni": None},
                {"no_sni": not default},
            ):
                override = request_options.get("no_sni")
                no_sni = default if override is None else override
                response = session.get(url, **request_options)
                if isinstance(session, requests.AsyncSession):
                    response = await response
                assert response.status_code == 200
                assert response.url == url and response.text == f"{HOST}:{port}"
                local_port = response.local_port
                assert local_port == ports.setdefault(no_sni, local_port)
                hello = hellos[local_port]
                if no_sni:
                    assert tuple(hello) == FIREFOX155_ORDER[1:]
                else:
                    name = HOST.encode()
                    assert tuple(hello) == FIREFOX155_ORDER
                    assert hello[0] == bytes((0, len(name) + 3, 0, 0, len(name))) + name
            assert len(hellos) == 2


def test_no_sni_keeps_hostname_verification(ca):
    authority, cafile = ca
    with tls_listener(authority.issue_cert("wrong-san.test")) as (port, hellos):
        with pytest.raises(SSLError, match="matches target hostname") as exc:
            requests.get(
                f"https://{HOST}:{port}/",
                impersonate="firefox155",
                no_sni=True,
                verify=cafile,
                curl_options=resolve(port),
                timeout=3,
            )
        assert exc.value.code == 60
        assert len(hellos) == 1 and 0 not in next(iter(hellos.values()))


@pytest.mark.parametrize(
    "target, version, curl_options, missing",
    [
        ("edge101", "v1", {}, "TCP"),
        ("firefox155", "v3only", {}, "HTTP/3"),
        ("firefox155", "v1", {CurlOpt.HTTP_VERSION: CurlHttpVersion.V3ONLY}, "HTTP/3"),
        ("chrome152", "v3", {}, "TCP"),
    ],
)
def test_no_sni_requires_order_for_every_allowed_transport(
    ca, target, version, curl_options, missing
):
    authority, cafile = ca
    with tls_listener(authority.issue_cert(HOST)) as (port, hellos):
        with pytest.raises(ImpersonateError, match=f"{target} has no {missing}"):
            requests.get(
                f"https://{HOST}:{port}/",
                impersonate=target,
                http_version=version,
                no_sni=True,
                verify=cafile,
                curl_options={**resolve(port), **curl_options},
                timeout=3,
            )
        assert not hellos


def test_no_sni_allows_raw_tls_order_override(ca):
    authority, cafile = ca
    with tls_listener(authority.issue_cert(HOST)) as (port, hellos):
        response = requests.get(
            f"https://{HOST}:{port}/",
            impersonate="firefox155",
            no_sni=True,
            verify=cafile,
            curl_options={
                **resolve(port),
                CurlOpt.TLS_EXTENSION_ORDER: "-".join(map(str, FIREFOX155_ORDER)),
            },
            timeout=3,
        )
        assert response.status_code == 200
        assert tuple(hellos[response.local_port]) == FIREFOX155_ORDER


@pytest.mark.asyncio
async def test_no_sni_preserves_native_quic_permutation(ca, tmp_path, monkeypatch):
    tls = pytest.importorskip("aioquic.tls")
    from aioquic.asyncio import QuicConnectionProtocol, serve
    from aioquic.h3.connection import H3_ALPN, H3Connection
    from aioquic.h3.events import HeadersReceived
    from aioquic.quic.configuration import QuicConfiguration

    hellos = []
    pull_hello = tls.pull_client_hello

    def read_hello(buf):
        start = buf.tell()
        hello = pull_hello(buf)
        hellos.append(client_hello_extensions(buf.data_slice(start, buf.tell())))
        return hello

    monkeypatch.setattr(tls, "pull_client_hello", read_hello)

    class H3Server(QuicConnectionProtocol):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.h3 = H3Connection(self._quic)

        def quic_event_received(self, event):
            for headers in self.h3.handle_event(event):
                if isinstance(headers, HeadersReceived):
                    body = dict(headers.headers)[b":authority"]
                    self.h3.send_headers(headers.stream_id, [(b":status", b"200")])
                    self.h3.send_data(headers.stream_id, body, end_stream=True)

    authority, cafile = ca
    cert = authority.issue_cert(HOST)
    certfile, keyfile = tmp_path / "leaf.pem", tmp_path / "key.pem"
    cert.cert_chain_pems[0].write_to_path(certfile)
    cert.private_key_pem.write_to_path(keyfile)
    config = QuicConfiguration(is_client=False, alpn_protocols=H3_ALPN)
    config.load_cert_chain(certfile, keyfile)
    server = await serve("127.0.0.1", 0, configuration=config, create_protocol=H3Server)
    try:
        port = server._transport.get_extra_info("sockname")[1]
        for mode in (False, *([True] * 8)):
            async with requests.AsyncSession(
                impersonate="chrome152",
                http_version="v3only",
                verify=cafile,
                curl_options=resolve(port),
                timeout=3,
            ) as session:
                response = await session.get(f"https://{HOST}:{port}/", no_sni=mode)
                assert response.status_code == 200 and response.text == f"{HOST}:{port}"
    finally:
        server.close()
        await asyncio.sleep(0)

    baseline, *filtered = hellos
    assert 0 in baseline and len(filtered) == 8
    assert all(set(hello) == set(baseline) - {0} for hello in filtered)
    assert len({tuple(hello) for hello in filtered}) > 1
