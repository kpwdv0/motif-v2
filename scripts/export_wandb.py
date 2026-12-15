import wandb, json
api = wandb.Api(timeout=60)
out = []
for r in api.runs("kpwd-n-a/motif-memory"):
    s = {k: v for k, v in r.summary._json_dict.items() if not k.startswith("_") and isinstance(v, (int, float))}
    out.append({"name": r.name, "id": r.id, "state": r.state, "created": r.created_at, "url": r.url, "summary": s,
                "config": {k: v for k, v in r.config.items() if not isinstance(v, (dict, list))}})
print(json.dumps(out))
