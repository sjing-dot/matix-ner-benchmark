"""Train one GLiNER2 checkpoint locally. --dry-run only checks assets and collation."""
import argparse
import gc
import json
import logging
import math
import csv
import random
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from evaluation.reporting import headline
from evaluation.runner import metrics
from training.finetuning import (
    GIB, MODELS, ROOT, RUNS, append, training_inputs, atomic, collate, digest,
    environment, initialise, load_weights, memory, predict, preflight,
    read, require, save, select_device,
)

DEFAULTS = dict(epochs=5, batch_size=2, gradient_accumulation=4, learning_rate=2e-5,
                weight_decay=.01, warmup_ratio=.1, seed=42, patience=2, tokenizer="v2",
                training_method="full", gradient_checkpointing=False, save_every=100)
LOG = logging.getLogger("local.training")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="saudi")
    p.add_argument("--schema", choices=("readable","descriptive"), help="controlled input profile and final-epoch calibration")
    p.add_argument("--device", choices=("auto","mps","cpu"), default="auto")
    p.add_argument("--training-method", choices=("full","partial","frozen","lora"))
    p.add_argument("--tokenizer", choices=("v2","original"))
    p.add_argument("--gradient-checkpointing", action="store_true", default=None)
    for key,v in DEFAULTS.items():
        if type(v) in (float,int):
            p.add_argument("--"+key.replace("_","-"), type=type(v), help=f"default {v}")
    p.add_argument("--output-dir", type=Path, help="parent for numbered runs (default results/finetuning/MODEL)")
    p.add_argument("--resume", nargs="?", const="latest", metavar="RUN_DIR")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--evaluate-after-training", action="store_true")
    return p.parse_args(argv)


def options(args, saved=None):
    opts = {}
    for k,default in DEFAULTS.items():
        v = getattr(args,k)
        if saved is not None:
            require(v is None or v==saved[k], f"{k} differs from saved run. Omit it or start a new run.")
            v = saved[k]
        opts[k] = default if v is None else v
    for k in ("batch_size","gradient_accumulation","epochs","patience","save_every"):
        require(opts[k]>0, f"{k} must be positive")
    require(0<=opts["seed"]<2**32 and 0<=opts["warmup_ratio"]<1, "Invalid seed or warmup ratio")
    require(0<opts["learning_rate"]<math.inf and 0<=opts["weight_decay"]<math.inf, "Invalid optimizer settings")
    require(not (opts["training_method"]=="frozen" and opts["gradient_checkpointing"]),
            "Frozen encoder does not need gradient checkpointing. Omit --gradient-checkpointing.")
    return opts


def reserve(parent):
    parent.mkdir(parents=True, exist_ok=True)
    i = 1
    while True:
        path = parent/f"run_{i:03}"
        try:
            path.mkdir(mode=0o700)
            return path
        except FileExistsError:
            i += 1


def resume_path(parent, choice):
    if choice!="latest":
        run = Path(choice).expanduser().resolve()
    else:
        runs = [x for x in parent.glob("run_*") if x.name[4:].isdigit()
                and (x/"latest_checkpoint/state.pt").is_file() and not (x/"selection.json").exists()]
        require(runs, f"No unfinished checkpoint under {parent}. Start a new run without --resume.")
        run = max(runs,key=lambda x:int(x.name[4:]))
    require(not (run/"selection.json").exists(), "Run already completed. Use compare_models.py.")
    require((run/"latest_checkpoint/state.pt").is_file(), f"No resumable state in {run}")
    return run


def random_state(device):
    np_state = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                numpy=(np_state[0],np_state[1].tolist(),*np_state[2:]),
                mps=torch.mps.get_rng_state() if device=="mps" else None)


def restore_random(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if device=="mps":
        torch.mps.set_rng_state(state["mps"])


def save_state(path, state):
    atomic(path, lambda tmp: torch.save(state,tmp))
    LOG.info("Saved %s (%.2f GiB)", path, path.stat().st_size/GIB)


def choose_thresholds(scores):
    def key(row):
        return row["f1"], -row["fpr"], row["request_accuracy"], row["threshold"]
    eligible = [row for row in scores if row["fpr"]<=.05]
    require(eligible, "No threshold met validation FPR <= 5%. No development data was used.")
    return max(scores,key=key), max(eligible,key=key)


def calibrate(run, config, path, records):
    """Rebuild the selected model on CPU before reading any development examples."""
    opts = config["options"]
    model,base = initialise(path,opts["tokenizer"],opts["training_method"])
    controlled = bool(config.get("schema"))
    file = run/("latest_checkpoint/state.pt" if controlled else "best_checkpoint/weights.pt")
    chosen = load_weights(model,file)
    require(chosen["config_hash"]==digest(run/"config.json"),"Mismatched calibration checkpoint")
    model.eval()
    settings = config["assets"]["settings"]
    grid = ([.50,.60,.65,.70,.75,.80,.85,.90] if controlled else
            sorted({settings["threshold"],.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99,1.}))
    scores = []
    for threshold in tqdm(grid,desc="CPU validation thresholds",mininterval=2):
        results = predict(base,settings,threshold,records)
        scores.append(dict(threshold=threshold,**metrics(results)))
        save(run/"calibration.json",scores)
        print(f"Validation {threshold:g} {headline(scores[-1])}", flush=True)
    best,safe = choose_thresholds(scores)
    epoch = chosen["progress"]["epoch"]-1 if controlled else chosen["epoch"]
    selection = dict(epoch=epoch, validation_f1=best["f1"] if controlled else chosen["f1"],
                     config_hash=chosen["config_hash"], weights=str(file.relative_to(run)),
                     sha256=digest(file), fixed=.60,
                     original=settings["threshold"], calibrated=best["threshold"],
                     conservative=safe["threshold"], validation_fpr=safe["fpr"],
                     source="synthetic V2 validation only", tokenizer=opts["tokenizer"])
    save(run/"selection.json",selection)
    return selection


def schedule(step, total, warmup):
    if step<warmup:
        return (step+1)/warmup
    return max(0.,(total-step)/max(total-warmup,1))


def loss_for(model, base, items, training):
    batch = collate(base,items)
    output = model(batch)
    loss = output.total_loss
    require(loss is not None and math.isfinite(loss.item()), "Missing or non-finite native boundary loss")
    if training:
        require(loss.requires_grad and "record_field_loss" in output.losses,
                "Missing gradient path or dropped GLiNER2 record loss")
    return loss


@torch.no_grad()
def validation(model, base, data, settings, size):
    model.eval()
    records,items = data
    loss = 0.
    for i in range(0,len(items),size):
        group = items[i:i+size]
        loss += loss_for(model,base,group,False).item()*len(group)
    results = predict(base,settings,settings["threshold"],records)
    return dict(validation_loss=loss/len(items),**metrics(results))


def trim_uncommitted(run, step):
    # A sudden shutdown can leave log entries beyond the durable optimizer boundary.
    for name in ("training_history.csv","memory_usage.csv"):
        path = run/name
        if path.exists():
            with path.open(encoding="utf-8") as f:
                kept = [r for r in csv.DictReader(f) if r.get("step","").isdigit()
                        and int(r["step"])<=step and None not in r.values()]
            def rewrite(tmp):
                for row in kept:
                    append(tmp,row)
            atomic(path,rewrite)


def fit(run, config, model, base, data, resume):
    from gliner2.training.trainer import ExtractorTrainer
    opts = config["options"]
    device = config["device"]
    bs, accum = opts["batch_size"], opts["gradient_accumulation"]
    items = data["train"][1]
    batches = math.ceil(len(items)/bs)
    total = math.ceil(batches/accum)*opts["epochs"]
    warm = round(total*opts["warmup_ratio"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=opts["learning_rate"], weight_decay=opts["weight_decay"], foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:schedule(step,total,warm))
    latest = run/"latest_checkpoint/state.pt"
    best = run/"best_checkpoint/weights.pt"
    fingerprint = digest(run/"config.json")
    state = dict(epoch=1,batch=0,step=0,loss_sum=0.,best_f1=-1.,best_epoch=0,stale=0,
                 seconds=0.,epoch_seconds=0.,history=[])
    if resume:
        checkpoint = load_weights(model,latest)
        require(checkpoint["config_hash"]==fingerprint,"Resume configuration hash mismatch")
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint["progress"]
        trim_uncommitted(run,state["step"])
        restore_random(checkpoint["rng"],device)
        del checkpoint
    started = time.monotonic()
    previous = state["seconds"]
    def snapshot():
        state["seconds"] = previous + time.monotonic()-started
        save_state(latest,dict(config_hash=fingerprint,progress=state,model=model.state_dict(),
                               optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                               rng=random_state(device)))

    def publish_epoch():
        # Latest is committed first. Replaying this after a crash also repairs a pending best copy.
        if state["best_epoch"]==state["epoch"]-1 and state["batch"]==0 and state["best_epoch"]:
            save_state(best,dict(config_hash=fingerprint,model=model.state_dict(),
                                 epoch=state["best_epoch"],f1=state["best_f1"]))
        if state["history"]:
            def write_history(tmp):
                fields = dict.fromkeys(k for row in state["history"] for k in row)
                for row in state["history"]:
                    append(tmp,fields | row)
            atomic(run/"validation_metrics.csv",write_history)

    if resume:
        publish_epoch()
    stop = False
    def interrupt(*_):
        nonlocal stop
        if stop:
            raise KeyboardInterrupt
        stop = True
        print("\nStopping at the next safe update boundary. Press again to stop immediately.",flush=True)
    signal.signal(signal.SIGINT,interrupt)
    moving = deque(maxlen=30)
    while state["epoch"]<=opts["epochs"] and (config.get("schema") or state["stale"]<opts["patience"]):
        epoch = state["epoch"]
        epoch_start = time.monotonic()
        carried = state["epoch_seconds"]
        order = list(range(len(items)))
        random.Random(opts["seed"]+epoch).shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        initial = state["batch"]
        with tqdm(total=batches,initial=initial,desc=f"Epoch {epoch}/{opts['epochs']} batch",
                  mininterval=1.5,unit="batch",dynamic_ncols=True) as bar:
            for start in range(initial,batches,accum):
                end = min(start+accum,batches)
                count = min(len(items),end*bs)-start*bs
                # Native boundary schedules. Preserve all original targets for marginal losses.
                head = base.boundary_head
                head.set_gold_injection_prob(ExtractorTrainer._gold_injection_probability(
                    state["step"]/total,1.,.25,.15))
                ramp = head.settings.consistency_warmup_steps
                head.set_consistency_scale(min(1.,state["step"]/ramp) if ramp else 1.)
                head.set_soft_iou_scale(ExtractorTrainer._soft_iou_anneal_scale(
                    state["step"],head.settings.soft_iou_anneal_steps))
                lr = optimizer.param_groups[0]["lr"]
                for j in range(start,end):
                    examples = [items[k] for k in order[j*bs:(j+1)*bs]]
                    loss = loss_for(model,base,examples,True)
                    value = loss.item()
                    (loss*(len(examples)/count)).backward()
                    del loss
                    state["loss_sum"] += value*len(examples)
                    moving.append(value)
                    bar.update(1)
                norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
                require(norm>0, "No trainable gradients. Verify method and target masks.")
                if not state["step"]:
                    probe = next((p for p in reversed(params) if p.grad is not None and
                                  p.numel()<=2_000_000 and p.grad.detach().abs().max().item()>0),None)
                    require(probe is not None, "No nonzero gradient found on a trainable layer")
                    before = probe.detach().clone()
                optimizer.step()
                if not state["step"]:
                    require(not torch.equal(before,probe.detach()), "First optimizer update did not change weights")
                    LOG.info("Verified first parameter update, gradient norm %.6f",norm)
                    del before,probe
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                state.update(step=state["step"]+1,batch=end,
                             epoch_seconds=carried+time.monotonic()-epoch_start)
                elapsed = previous + time.monotonic()-started
                speed = (end-initial)/max(.001,time.monotonic()-epoch_start)
                remaining = (opts["epochs"]-epoch)*batches+batches-end
                stats = memory(device)
                progress = dict(epoch=epoch,epochs=opts["epochs"],batch=end,batches=batches,
                    step=state["step"],loss=value,moving_loss=sum(moving)/len(moving),
                    train_loss=state["loss_sum"]/min(end*bs,len(items)),lr=lr,grad_norm=norm,
                    batches_s=speed,elapsed_s=round(elapsed,2),eta_s=round(remaining/speed))
                append(run/"training_history.csv",progress)
                append(run/"memory_usage.csv",dict(step=state["step"],epoch=epoch,batch=end,**stats))
                save(run/"status.json",dict(phase="training",**progress,**stats))
                suffix = f"loss {value:.4f} avg {progress['moving_loss']:.4f} lr {lr:.2g} RSS {stats['rss_mib']}M"
                if device=="mps":
                    suffix += f" MPS {stats['mps_mib']}M"
                bar.set_postfix_str(suffix,refresh=False)
                if state["step"]==1 or state["step"]%20==0:
                    LOG.info("%s",progress)
                if stop or state["step"]==1 or (state["step"]%opts["save_every"]==0 and end<batches):
                    snapshot()
                if stop:
                    raise KeyboardInterrupt
        save(run/"status.json",dict(phase="validation",epoch=epoch,step=state["step"]))
        measured = validation(model,base,data["validation"],config["assets"]["settings"],bs)
        improved = measured["f1"]>state["best_f1"]
        if improved:
            state.update(best_f1=measured["f1"],best_epoch=epoch,stale=0)
        else:
            state["stale"] += 1
        row = dict(epoch=epoch,step=state["step"],train_loss=state["loss_sum"]/len(items),
                   lr=lr if initial<batches else scheduler.get_last_lr()[0],
                   epoch_s=round(carried+time.monotonic()-epoch_start,2),
                   elapsed_s=round(previous+time.monotonic()-started,2),**measured)
        row.update(memory(device))
        state["history"].append(row)
        state.update(epoch=epoch+1,batch=0,loss_sum=0.,epoch_seconds=0.)
        snapshot()
        publish_epoch()
        LOG.info("Epoch %s %s",epoch,row)
        print(f"Epoch {epoch} train {row['train_loss']:.4f} val {row['validation_loss']:.4f} "
              f"{headline(row)} "
              f"lr {row['lr']:.2g} RSS {row['rss_mib']} MiB ({row['epoch_s']}s)",flush=True)
        if stop:
            raise KeyboardInterrupt
    return state


def mps_linear(layer, input):
    # PyTorch 2.8 MPS linear can overread expanded queries and request a
    # channels-last weight gradient for 4D input. Project independent rows.
    if input.ndim < 4:
        return torch.nn.functional.linear(input, layer.weight, layer.bias)
    rows = input.contiguous().view(-1, layer.in_features)
    output = torch.nn.functional.linear(rows, layer.weight, layer.bias)
    return output.view(*input.shape[:-1], layer.out_features)


def run_training(args, parent, run):
    saved = read(run/"config.json") if args.resume else None
    opts = options(args,saved["options"] if saved else None)
    device = select_device(args.device)
    if saved:
        require(device==saved["device"] and args.model==saved["assets"]["model"],
                "Resume with the original model and device. Use a new run to change hardware or method.")
    torch.set_num_threads(4)
    env = environment(device,next(p for p in [parent,*parent.parents] if p.exists()))
    print(f"{env['architecture']} torch {torch.__version__} MPS available={env['mps_available']} "
          f"device={device} {args.model} {opts['training_method']} {opts['tokenizer']}",flush=True)
    if run:
        save(run/("resume_environment.json" if saved else "environment.json"),env)
    schema = args.schema
    if saved:
        require(schema is None or schema==saved.get("schema"), "Resume with the original schema")
        schema = saved.get("schema")
    path, info, (data,manifest) = training_inputs(args.model,schema)
    random.seed(opts["seed"])
    np.random.seed(opts["seed"])
    torch.manual_seed(opts["seed"])
    model,base = initialise(path,opts["tokenizer"],opts["training_method"],opts["gradient_checkpointing"])
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    config = dict(options=opts,device=device,assets=info,dataset=manifest,precision="fp32",
                  trainable=trainable,total=total,optimizer="AdamW",clip=1.,workers=0,
                  effective_batch=opts["batch_size"]*opts["gradient_accumulation"],
                  validation_threshold=info["settings"]["threshold"],versions=env["versions"])
    if schema:
        config["schema"] = schema
    if saved:
        require(config==saved,"Configuration, dependency, model or data hash changed. Use a fresh run.")
    print(json.dumps(manifest["counts"],ensure_ascii=False))
    required = (total*12+trainable*16)/GIB+1
    print(f"{trainable:,}/{total:,} trainable, {env['disk_free_gib']:.1f} GiB free, "
          f"allow {required:.1f} GiB including atomic checkpoint replacement.",flush=True)
    if run and not saved:
        save(run/"config.json",config)
    if not args.dry_run:
        require(env["disk_free_gib"]>=required, "Insufficient disk space for recoverable checkpoints")
    preflight(base,data,opts["batch_size"],opts["tokenizer"])
    print("Verified native V2 targets, source offsets and inference tokenization.",flush=True)
    if args.dry_run:
        print("Dry run complete. No forward pass, optimizer, checkpoint write or development evaluation.")
        return
    for name in ("latest_checkpoint","best_checkpoint"):
        folder = run/name
        if not saved:
            base.processor.tokenizer.save_pretrained(str(folder))
            save(folder/"training_config.json",config)
    model.to(device)
    if device == "mps":
        for layer in model.modules():
            if type(layer) is torch.nn.Linear:
                layer.forward = mps_linear.__get__(layer)
        LOG.info("Using row-wise linear projections for high-rank MPS inputs")
    old = signal.getsignal(signal.SIGINT)
    try:
        progress = fit(run,config,model,base,data,bool(saved))
    finally:
        signal.signal(signal.SIGINT,old)
    del model,base
    gc.collect()
    if device=="mps":
        torch.mps.empty_cache()
    save(run/"status.json",dict(phase="calibrating",best_epoch=progress["best_epoch"]))
    selection = calibrate(run,config,path,data["validation"][0])
    require(digest(path/"model.safetensors")==info["hashes"]["model.safetensors"],"Original model changed")
    save(run/"status.json",dict(phase="trained",training_s=progress["seconds"],selection=selection))
    LOG.info("Frozen selection %s",selection)
    print("Frozen selection",selection,flush=True)


def main(argv=None):
    args = arguments(argv)
    parent = (args.output_dir or RUNS/args.model).expanduser().resolve()
    require(not parent.is_relative_to(ROOT) or parent.is_relative_to((ROOT/"results").resolve()),
            "Use an output directory under ignored results/ or outside the repository.")
    if args.dry_run:
        require(not args.resume,"Use --dry-run without --resume")
        run_training(args,parent,None)
        return
    run = resume_path(parent,args.resume) if args.resume else reserve(parent)
    import fcntl
    with (run/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (run/"selection.json").exists(),"Run already completed")
        logging.basicConfig(filename=run/"training.log",level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s",force=True)
        logging.captureWarnings(True)
        print(f"Run {run}",flush=True)
        LOG.info("Starting %s",vars(args))
        save(run/"status.json",dict(phase="preflight"))
        try:
            run_training(args,parent,run)
        except (Exception,KeyboardInterrupt) as exc:
            interrupted = isinstance(exc,KeyboardInterrupt)
            LOG.exception("Stopped")
            state = read(run/"status.json")
            state.update(phase="interrupted" if interrupted else "failed",error=str(exc))
            save(run/"status.json",state)
            if (run/"latest_checkpoint/state.pt").exists():
                print(f"Resume saved progress with python train.py --model {args.model} --resume '{run}'")
            else:
                print("No complete checkpoint yet. Start a fresh run.")
            if interrupted:
                raise SystemExit(130)
            raise
    if args.evaluate_after_training:
        # Execute a clean CPU process after releasing training and accelerator memory.
        cmd = [sys.executable,str(ROOT/"compare_models.py"),"--run-dir",str(run)]
        finished = subprocess.run(cmd)
        if finished.returncode:
            LOG.error("Evaluation failed after training. Exit code %s",finished.returncode)
            sys.exit(f"Training saved. Retry evaluation with python compare_models.py --run-dir '{run}'")
    else:
        print(f"Evaluate with python compare_models.py --run-dir '{run}'")


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        tip = ""
        if isinstance(exc,(MemoryError,RuntimeError,NotImplementedError)):
            tip = ("\nFor memory pressure start a fresh run with --batch-size 1 "
                   "--gradient-accumulation 8 --training-method lora. For unsupported MPS operations "
                   "use a fresh run with --device cpu.")
        sys.exit(f"{type(exc).__name__}: {exc}{tip}")
