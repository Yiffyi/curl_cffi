"""Generate native TLS extension orders from the pinned impersonate curl.patch."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def generate(patch: str, version: str) -> str:
    _, marker, rest = patch.partition(
        "diff --git a/lib/impersonate.c b/lib/impersonate.c\n"
    )
    if not marker:
        raise ValueError("curl.patch does not contain lib/impersonate.c")
    source = rest.split("\ndiff --git ", 1)[0]
    rows = {}
    for entry in re.split(r"^\+  \{$", source, flags=re.M):
        target = re.search(r'^\+    \.target = "([^"]+)",', entry, re.M)
        if target is None:
            continue
        orders = []
        for field in ("tls_extension_order", "http3_tls_extension_order"):
            value = re.search(rf"^\+    \.{field} = (.*),$", entry, re.M)
            if value is None or value[1] == "NULL":
                orders.append(None)
            else:
                order = re.fullmatch(r'"([0-9]+(?:-[0-9]+)*)"', value[1])
                if order is None:
                    raise ValueError(f"{target[1]}: unexpected {field}: {value[1]}")
                orders.append(order[1])
        if any(orders):
            rows[target[1]] = tuple(orders)
    if not rows:
        raise ValueError("No native preset extension orders found")

    header = (
        f"# Generated from curl-impersonate v{version} patches/curl.patch "
        "(lib/impersonate.c).\n"
        "# Regenerate with scripts/generate_native_tls_orders.py after "
        "make preprocess.\n"
        "\n"
        "# Native target -> (TCP order, QUIC-specific order).\n"
        "NATIVE_TLS_EXTENSION_ORDERS: dict[str, tuple[str | None, str | None]] = {"
    )
    lines = [header]
    for target, (tcp, quic) in sorted(rows.items()):
        lines.extend(
            [
                f'    "{target}": (',
                f"        {json.dumps(tcp) if tcp else 'None'},",
                f"        {json.dumps(quic) if quic else 'None'},",
                "    ),",
            ]
        )
    return "\n".join([*lines, "}", ""])


def main() -> None:
    build_script = (ROOT / "scripts/build.py").read_text(encoding="utf-8")
    version = re.search(r'^__version__ = "([^"]+)"$', build_script, re.M)[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "patch",
        nargs="?",
        type=Path,
        default=ROOT / f"curl-impersonate-{version}/patches/curl.patch",
    )
    patch = parser.parse_args().patch.read_text(encoding="utf-8")
    output = ROOT / "curl_cffi/requests/_native_tls_orders.py"
    output.write_text(generate(patch, version), encoding="utf-8")


if __name__ == "__main__":
    main()
