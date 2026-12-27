"""answercache serve: the proxy. answercache compare: what the check in code sees between two questions."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

from .checks import FullCheck, Learned, differences, kind


def upstream(url: str, key: str = ""):
    def ask(body: dict) -> dict:
        head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
        with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), head), timeout=600) as reply:
            return json.load(reply)

    return ask


def build(args):
    from .assets import ROOT
    from .cache import AnswerCache, CodeCheck
    from .embed import Encoder
    from .service import create_app

    spec = json.loads((ROOT / "data_spec" / "checks.json").read_text(encoding="utf-8"))[args.tuned_on]
    encoder = Encoder("e5")
    check = FullCheck(Learned(**spec["learned"]), spec["with margin"]["learned"]) if args.check == "learned" else CodeCheck(args.similarity)
    cache = AnswerCache(lambda text: encoder.questions([text])[0], check, args.db, args.ttl)
    return create_app(cache, upstream(args.upstream, os.environ.get("UPSTREAM_API_KEY", "")), args.audit)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="answercache", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="OpenAI-compatible proxy with the cache in front of the model")
    serve.add_argument("--upstream", required=True, help="URL of the model, for instance http://localhost:8080")
    serve.add_argument("--check", choices=["learned", "code"], default="learned")
    serve.add_argument("--tuned-on", choices=["documents", "bank"], default="documents", help="which design set the learned check and its threshold come from")
    serve.add_argument("--similarity", type=float, default=0.96, help="threshold of --check code")
    serve.add_argument("--db", default="answers.db")
    serve.add_argument("--ttl", type=float, default=86_400, help="seconds that an answer lives")
    serve.add_argument("--audit", type=float, default=0.02, help="share of the hits that are also asked to the model, to compare")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8090)
    compare = commands.add_parser("compare", help="differences that the code finds between two questions")
    compare.add_argument("asked")
    compare.add_argument("stored")
    args = parser.parse_args(argv)
    if args.command == "compare":
        found = differences(args.asked, args.stored)
        print(json.dumps({"differences": found, "asks for": [kind(args.asked), kind(args.stored)]}, ensure_ascii=False))
        raise SystemExit(1 if found else 0)
    import uvicorn

    uvicorn.run(build(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
