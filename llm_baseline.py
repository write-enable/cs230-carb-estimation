"""
Zero-shot multimodal LLM baseline: ask a general-purpose model to estimate the
carbohydrates in each official test image, with no training on Nutrition5k.

Two providers:
  --provider bedrock    (default) Amazon Bedrock through boto3's Converse API, so the
                        same code works for any Bedrock vision model (Claude, Amazon
                        Nova, Llama, ...). Needs AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
                        and AWS_REGION in the environment; --model is the model ID or
                        inference-profile ID copied from the Bedrock console.
  --provider anthropic  the Anthropic API directly (needs ANTHROPIC_API_KEY).
The run is resumable: finished dishes are skipped on restart.

  python llm_baseline.py --data_root /content/data --model <bedrock model id> --out_dir results/llm_x --limit 20
  python llm_baseline.py --data_root /content/data --model <bedrock model id> --out_dir results/llm_x

Writes test_predictions.csv (+ raw_responses.jsonl) and metrics.json in the
same format as train_carb.py, so summarize_results.py picks it up.
"""
import argparse, base64, csv, io, json, os, re, sys, time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carb_common import build_splits, carb_metrics, save_json

SYSTEM = ("You are a registered dietitian who estimates the nutritional content of meals "
          "from photos.")
PROMPT = (
    "This is an overhead photo of a single cafeteria plate. Estimate the total "
    "carbohydrate content, in grams, of all the food on the plate. First identify each "
    "food item and estimate its weight and carbohydrates, then add them up.\n\n"
    "Respond with JSON only, no other text, in exactly this format:\n"
    '{"items": [{"name": "...", "grams": 0, "carbs_g": 0}], "total_carbs_g": 0}'
)


def image_jpeg(path, max_side=640):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_caller(provider, model):
    """Returns ask(jpeg_bytes) -> reply text."""
    if provider == "bedrock":
        import boto3
        client = boto3.client("bedrock-runtime",
                              region_name=os.environ.get("AWS_REGION", "us-east-1"))

        def ask(jpeg):
            resp = client.converse(
                modelId=model,
                system=[{"text": SYSTEM}],
                messages=[{"role": "user", "content": [
                    {"image": {"format": "jpeg", "source": {"bytes": jpeg}}},
                    {"text": PROMPT}]}],
                inferenceConfig={"maxTokens": 800})
            return "".join(c.get("text", "") for c in resp["output"]["message"]["content"])
        return ask

    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY

    def ask(jpeg):
        b64 = base64.standard_b64encode(jpeg).decode()
        resp = client.messages.create(
            model=model, max_tokens=800, system=SYSTEM,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64",
                                             "media_type": "image/jpeg", "data": b64}},
                {"type": "text", "text": PROMPT}]}])
        return "".join(b.text for b in resp.content if b.type == "text")
    return ask


def parse_total(text):
    """Pull total_carbs_g out of the reply; fall back to the last number."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return float(json.loads(m.group(0))["total_carbs_g"])
        except (ValueError, KeyError, TypeError):
            pass
    m = re.search(r'"?total_carbs_g"?\s*:\s*([0-9]+(?:\.[0-9]+)?)', text)
    if m:
        return float(m.group(1))
    nums = re.findall(r"[0-9]+(?:\.[0-9]+)?", text)
    return float(nums[-1]) if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out_dir", default="results/llm_claude")
    ap.add_argument("--provider", choices=["bedrock", "anthropic"], default="bedrock")
    ap.add_argument("--model", required=True,
                    help="Bedrock model/inference-profile ID, or Anthropic model name")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test dishes (0 = all)")
    ap.add_argument("--max_retries", type=int, default=5)
    args = ap.parse_args()

    ask = make_caller(args.provider, args.model)
    os.makedirs(args.out_dir, exist_ok=True)

    meta, _, _, test_ids = build_splits(args.data_root, "grouped")   # test = official split
    if args.limit:
        test_ids = test_ids[:args.limit]
    pred_path = os.path.join(args.out_dir, "test_predictions.csv")
    raw_path = os.path.join(args.out_dir, "raw_responses.jsonl")

    done = {}
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            for r in csv.DictReader(f):
                done[r["dish_id"]] = float(r["pred_carb"])
    new_file = not os.path.exists(pred_path)
    fpred = open(pred_path, "a", newline=""); w = csv.writer(fpred)
    if new_file:
        w.writerow(["dish_id", "true_carb", "pred_carb"])
    fraw = open(raw_path, "a")

    img_root = os.path.join(args.data_root, "imagery", "realsense_overhead")
    todo = [d for d in test_ids if d not in done]
    print(f"{len(done)} already done, {len(todo)} to go, model {args.model}")
    n_fail = 0
    for k, d in enumerate(todo, 1):
        jpeg = image_jpeg(os.path.join(img_root, d, "rgb.png"))
        text, pred = None, None
        for attempt in range(args.max_retries):
            try:
                text = ask(jpeg)
                pred = parse_total(text)
                break
            except Exception as e:                      # throttling, timeouts, ...
                if "AccessDenied" in type(e).__name__ or "AccessDenied" in str(e) or \
                   "ValidationException" in str(e):
                    raise SystemExit(f"Stopping: {e}\nCheck model access in the Bedrock "
                                     "console, the model ID and the region.")
                wait = 2 ** attempt * 5
                print(f"  {d}: {type(e).__name__}: {e} -- retrying in {wait}s")
                time.sleep(wait)
        fraw.write(json.dumps({"dish_id": d, "response": text}) + "\n"); fraw.flush()
        if pred is None:
            n_fail += 1
            print(f"  {d}: no usable answer, skipped")
            continue
        done[d] = max(pred, 0.0)
        w.writerow([d, round(meta[d]["carb"], 3), round(done[d], 3)]); fpred.flush()
        if k % 25 == 0:
            print(f"  {k}/{len(todo)}")
    fpred.close(); fraw.close()

    ids = [d for d in test_ids if d in done]
    pred = np.array([done[d] for d in ids]); true = np.array([meta[d]["carb"] for d in ids])
    result = {"config": {"method": "llm_zero_shot", "provider": args.provider,
                         "model": args.model, "prompt": PROMPT},
              "n_answered": len(ids), "n_requested": len(test_ids), "n_failed": n_fail,
              "test": carb_metrics(pred, true)}
    if not args.limit:
        save_json(os.path.join(args.out_dir, "metrics.json"), result)
    m = result["test"]
    print(f"\n{args.model}: test MAE {m['mae']:.2f} g on {len(ids)} dishes | "
          f"within 15 g {m['within_15g_pct']:.1f}% | signed err {m['mean_signed_error']:+.2f} g")
    if args.limit:
        print("(--limit run: metrics.json not written; rerun without --limit for the full set)")


if __name__ == "__main__":
    main()
