"""Reject specific HumanSignal (Label Studio Enterprise) annotations and send them back to the same annotator's queue.
Takes either a CSV with an `annotation_id` column (e.g. data/annotation-qc/Hausa_lalaabubakarsadiq_short.csv) or a HumanSignal
export plus an annotator email (all of that annotator's annotations), and posts one review per annotation with accepted=false and reject_action=requeue ("Reject and return to annotator"). Only the listed annotations are
touched, never the other annotators' annotations on the same tasks.
Before running, make "Reject and return to annotator" available under Project Settings > Review > Reject Options.
Token: user icon > Account & Settings > Personal Access Tokens (or Legacy Tokens), exported as HUMANSIGNAL_API_KEY. A personal access
token is a JWT refresh token: it is exchanged here for a short-lived access token via POST /api/token/refresh (re-exchanged on 401);
a legacy token is sent as "Authorization: Token <key>" directly.

    python src/humansignal_reject.py --csv data/annotation-qc/Hausa_lalaabubakarsadiq_short.csv --dry-run
    python src/humansignal_reject.py --csv data/annotation-qc/Hausa_lalaabubakarsadiq_short.csv --comment "Please listen to the whole clip before rating."
    python src/humansignal_reject.py --csv data/annotations/Hausa.csv --annotator someone@example.com --dry-run     # every annotation by that annotator
"""
import argparse, os, sys, time
import pandas as pd, requests

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--csv", required=True); ap.add_argument("--annotator", help="keep only this annotator's rows (column `annotator`)")
ap.add_argument("--host", default="https://app.humansignal.com")
ap.add_argument("--comment", default="Please listen to the whole clip before rating; this one was submitted before the audio finished.")
ap.add_argument("--action", default="requeue", choices=["requeue", "redistribute", "remove"]); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
d = pd.read_csv(a.csv)
if a.annotator: d = d[d.annotator == a.annotator]
ids = d.annotation_id.astype(int).tolist()
print(f"{len(ids)} annotations from {a.csv}" + (f" by {a.annotator}" if a.annotator else "") + f": {ids[:10]}{' ...' if len(ids) > 10 else ''}")
if a.dry_run: print(f"dry run: would POST {a.host}/api/annotation-reviews/ with accepted=false, reject_action={a.action}, comment={a.comment!r}"); sys.exit()
key = os.environ.get("HUMANSIGNAL_API_KEY") or sys.exit("set HUMANSIGNAL_API_KEY")
is_pat = key.count(".") == 2                                      # JWT personal access token vs legacy hex token


def auth():
    if not is_pat: return {"Authorization": f"Token {key}"}
    r = requests.post(f"{a.host}/api/token/refresh", json={"refresh": key}, timeout=60); r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access']}"}    # access tokens last ~5 minutes


hdr = auth(); done = skipped = 0; session = requests.Session()


def call(method, url, **kw):
    """Request on a reused session, with token refresh on 401 and 5 attempts on timeouts / connection errors
    (single requests have taken >60 s, and the login node has refused new sockets)."""
    global hdr
    for attempt in range(5):
        try:
            r = session.request(method, url, headers=hdr, timeout=180, **kw)
            if r.status_code == 401 and is_pat: hdr = auth(); continue
            return r
        except requests.exceptions.RequestException as e: print(f"   {type(e).__name__}, retry {attempt + 1}"); time.sleep(10 * (attempt + 1))
    raise SystemExit(f"{method} {url} kept failing")


for i in ids:
    st = call("GET", f"{a.host}/api/annotations/{i}")
    if st.ok and st.json().get("state") == "REJECTED": skipped += 1; continue             # resumable: already rejected in an earlier run
    body = dict(annotation=i, accepted=False, reject_action=a.action, comment=a.comment)
    r = call("POST", f"{a.host}/api/annotation-reviews/", json=body)
    done += r.ok; print(f"  annotation {i}: HTTP {r.status_code} {r.json().get('state') if r.ok else r.text[:200]}")
    if not r.ok and done == 0: sys.exit("first request failed, stopping (check the token, the host and that 'Reject and return to annotator' is enabled)")
print(f"{done} annotations rejected and requeued now, {skipped} were already rejected, {len(ids) - done - skipped} failed")
