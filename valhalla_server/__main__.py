"""python -m valhalla_server            serve the API
python -m valhalla_server provision    encrypt the Valhalla engines
python -m valhalla_server build [id]   run decompose->fusion->bake->publish once
python -m valhalla_server keys ...     manage tenant API keys (add/list/revoke/limits)
python -m valhalla_server purge-cache  remove stale decrypted engines/weights
"""

from __future__ import annotations

import sys
import time

from valhalla_server import runtime
from valhalla_server.app import serve
from valhalla_server.pipeline import DEFAULT_SAMPLES, job_status, start_pipeline


def build(model_id: str) -> int:
    job = start_pipeline(model_id, "", 0.08, DEFAULT_SAMPLES)
    job_id = job["job_id"]
    while True:
        row = job_status(job_id)
        print(f"{row.get('status')} stage={row.get('stage')}", flush=True)
        if row.get("status") == "done":
            print(f"endpoint {row.get('endpoint')}")
            return 0
        if row.get("status") == "failed":
            print(f"error {row.get('error')}")
            return 1
        time.sleep(5)


def modelops(argv: list[str]) -> int:
    import argparse

    from valhalla_server.modelops import start_modelops
    from valhalla_server.pipeline import job_status as _status

    parser = argparse.ArgumentParser(prog="modelops")
    parser.add_argument("head_id")
    parser.add_argument("--base", required=True)
    parser.add_argument("--strength", type=float, default=0.08)
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--no-deploy", action="store_true")
    args = parser.parse_args(argv)
    job = start_modelops(args.head_id, args.base, args.strength, args.quant,
                         [], not args.no_deploy)
    job_id = job["job_id"]
    while True:
        row = _status(job_id)
        print(f"{row.get('status')} stage={row.get('stage')}", flush=True)
        if row.get("status") == "done":
            print(f"gguf {row.get('gguf')} verify={row.get('verify')}")
            return 0
        if row.get("status") == "failed":
            print(f"error {row.get('error')}")
            return 1
        time.sleep(10)


def keys(argv: list[str]) -> int:
    """Tenant API key admin (local, no server needed).

      keys add --tenant acme [--label "Acme pilot"] [--quota-requests N]
               [--quota-tokens N] [--rate-per-min R] [--burst B]
      keys list
      keys revoke <key_hash_prefix>
      keys limits <key_hash_prefix> [--quota-requests N|none] [--quota-tokens N|none]
                  [--rate-per-min R|none] [--burst B|none]

    Keys are stored as sha256 hashes in $VALHALLA_TENANCY_DB (default
    data/tenancy.db); the plaintext key is printed once by `add`. As soon
    as one active key exists, requests without a valid key get 401
    (VALHALLA_SERVER_KEY keeps working as the operator key).
    """
    import argparse

    from valhalla_server import config
    from valhalla_server.tenancy import KeyStore

    def opt_num(cast):
        def parse(v: str):
            return None if v.lower() == "none" else cast(v)
        return parse

    ap = argparse.ArgumentParser(prog="python -m valhalla_server keys", description=keys.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(config.TENANCY_DB))
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--tenant", required=True)
    a.add_argument("--label", default="")
    for p in (a,):
        p.add_argument("--quota-requests", type=int, default=None)
        p.add_argument("--quota-tokens", type=int, default=None)
        p.add_argument("--rate-per-min", type=float, default=None)
        p.add_argument("--burst", type=int, default=None)
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("prefix")
    lim = sub.add_parser("limits")
    lim.add_argument("prefix")
    lim.add_argument("--quota-requests", type=opt_num(int))
    lim.add_argument("--quota-tokens", type=opt_num(int))
    lim.add_argument("--rate-per-min", type=opt_num(float))
    lim.add_argument("--burst", type=opt_num(int))
    args = ap.parse_args(argv)
    store = KeyStore(args.db)
    if args.cmd == "add":
        try:
            key = store.add_key(args.tenant, args.label, args.quota_requests, args.quota_tokens,
                                args.rate_per_min, args.burst)
        except ValueError as exc:
            print(f"error: {exc}")
            return 2
        print(f"tenant {args.tenant}  quota_requests={args.quota_requests or 'unlimited'} "
              f"quota_tokens={args.quota_tokens or 'unlimited'} "
              f"rate_per_min={args.rate_per_min or config.RATE_PER_MIN} burst={args.burst or config.RATE_BURST}")
        print(f"API key: {key}")
        print("(store it now -- only its hash is kept)")
        return 0
    if args.cmd == "list":
        for k in store.list_keys():
            print(f"{k['key_hash'][:12]}  tenant={k['tenant']:<16} active={k['active']} "
                  f"quota_req={k['quota_requests'] if k['quota_requests'] is not None else '-'} "
                  f"quota_tok={k['quota_tokens'] if k['quota_tokens'] is not None else '-'} "
                  f"rate={k['rate_per_min'] if k['rate_per_min'] is not None else 'default'}"
                  f"/{k['burst'] if k['burst'] is not None else 'default'}  "
                  f"used: requests={k['requests'] or 0} tokens~={k['tokens'] or 0}  {k['label']}")
        return 0
    if args.cmd == "revoke":
        n = store.revoke(args.prefix)
    else:
        fields = {name: getattr(args, name) for name in ("quota_requests", "quota_tokens", "rate_per_min", "burst")
                  if f"--{name.replace('_', '-')}" in argv}
        n = store.set_limits(args.prefix, **fields)
    if n != 1:
        print(f"error: prefix matched {abs(n)} keys (need exactly 1, prefix >= 6 chars)")
        return 2
    print("ok")
    return 0


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "keys":
        raise SystemExit(keys(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "purge-cache":
        print(runtime.purge_stale_cache())
        return
    if len(sys.argv) > 1 and sys.argv[1] == "provision":
        for row in runtime.provision():
            print(f"{row['engine']} {row['format']} bytes={row['bytes']}")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        raise SystemExit(build(sys.argv[2] if len(sys.argv) > 2 else "unified-core-v1"))
    if len(sys.argv) > 1 and sys.argv[1] == "modelops":
        raise SystemExit(modelops(sys.argv[2:]))
    serve()


if __name__ == "__main__":
    main()

