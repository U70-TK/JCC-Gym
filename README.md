# JCC-Gym

A reinforcement-learning gym for 金铲铲之战 (JinChanChan), season 棱彩音乐盛典, patch 19.2d.

It simulates fights and whole eight-player games, trains a board scorer and a game-playing
policy on them, and turns the results into a meta report: lineup tiers, the strongest lineups
of each stage, how early lineups turn into late ones, and the best items for each champion.

Scope: lineups and items. Encounters are left out. Numbers come from JCC sources first; where
JCC publishes none, the TFT Set 19 value is used and labelled as such (`related/`,
`configs/game/tables.yaml`, `configs/game/tables/`).

## Setup

```bash
uv sync                                              # the main environment, .venv
uv run python -m jccgym.runtime install-hook         # GPU and process-title rules, see below
uv sync --project serving                            # the vLLM environment, serving/.venv
uv run python -m jccgym.runtime install-hook serving/.venv
uv run jccgym status                                 # GPUs, hook, content coverage
uv run pytest                                        # about a minute
```

### Shared-server rules

The hook (`src/jccgym/_hook.py`) runs in every interpreter of both environments:

- Only GPUs 4, 5, 6 and 7 are visible, whatever `CUDA_VISIBLE_DEVICES` asks for
  (`JCC_ALLOWED_GPUS` changes the list).
- Every process is titled `python`, so `nvidia-smi` and `ps` show no path. vLLM names its
  own worker `VLLM::EngineCore`.

Because of the plain title, a run cannot be found by its command line. Self-play writes its
process id to `<run>/policy/pid`; `kill $(cat runs/<name>/policy/pid)` stops it and the
processes it started.

### Why two environments

The server's NVIDIA driver (550.x) runs CUDA 12. vLLM pins torch exactly, and vLLM 0.33 and
later are built for CUDA 13 only, so vLLM 0.32.0 (the last release with a CUDA 12.9 build)
lives in `serving/` with its own torch. The main environment uses torch built for CUDA 12.6
and does not install vLLM.

## The pipeline

Every command reads `configs/`; trailing arguments override it (see Configuration).
`experiment=smoke` runs any stage in a minute or two with tiny models.

```bash
# 1. the board scorer: simulate fights, train, serve
uv run jccgym gen-fights                 # labelled board-versus-board fights
uv run jccgym train-scorer               # ModernBERT encoder, Transformers Trainer
uv run jccgym serve-scorer               # vLLM, /classify on 127.0.0.1:8431

# 2. the policy: start from the scripted player, then self-play
uv run jccgym pretrain-policy            # ModernBERT decoder learns the scripted player's decisions
uv run jccgym train-policy train/ppo=from_pretrained env.game.reward.per_round_win=0.01   # self-play PPO (TorchRL)
uv run jccgym eval-policy --games 64     # the latest checkpoint against scripted players: placement, actions taken

# 3. the report
uv run jccgym report                     # runs/<name>/report/report.md and report.json
uv run jccgym items 金克丝 --components 暴风之剑,反曲之弓,拳套,无用大棒    # best build from these components

# 4. data for a Jev-style advisor
uv run jccgym export-advisor             # decisions with measured option values, verl dataset layout
```

Other commands: `jccgym play` (speed check with scripted players), `jccgym config` (print the
composed configuration), `jccgym content coverage|smoke|play|skills|items|traits|augments` (the content
tools).

### Charts

`pretrain-policy`, `train-policy`, `train-scorer` and `report` each open a run on Weights &
Biases, in project `jcc-gym` of the account logged in on the machine (`wandb login`); the run's
link is printed when it starts. Settings are in `configs/tracking/wandb.yaml`.

| Run | What is charted |
|---|---|
| `train-policy` | per iteration: `play/` placement of each kind of seat, top-four and first-place rates; `ppo/` losses, entropy, KL, learning rate, steps used; `actions/` share of each kind of action the policy took; `data/` games, decisions, input length; `speed/` |
| `pretrain-policy` | `train/loss`, and per epoch `eval/action_accuracy` plus `eval/accuracy_<kind>` for buying, selling, moving, equipping and so on |
| `train-scorer` | `train/loss` and the evaluation metrics per epoch |
| `report` | the tier list, stage winners, transitions, forced switches and item builds as tables |

- `tracking=none` turns it off; `WANDB_MODE=offline` keeps the run on disk for `wandb sync`.
  If wandb cannot start, the run prints why and goes on without it.
- Uploaded: the metrics, the composed configuration, the git commit, and system charts for the
  GPUs of the run only. wandb's description of the machine (host, user, paths, git remote) is
  left out unless `tracking.metadata=true`.
- `experiment=smoke` and the tests open no run.

## What is in the report

| Question | How it is answered |
|---|---|
| Which lineups are S, S-, A+ ... | Every player's last board is named after its strongest traits (`5心之钢+4舞者`). Lineups are ranked by average final placement, pulled toward the lobby average when seen in few games, and graded by rank. |
| Which lineups win each stage | Every player combat is logged. Per stage: share of fights won and health lost per round while fielding the lineup. |
| What do early lineups turn into | The lineup at the end of stage 3 against the lineup at the end of stage 5: how often, units added and dropped, share of units kept, levels, final placement. |
| Is it worth switching to a given late lineup, and how | Forced switches: games are copied at the end of stage 3 and played out twice from the same random stream, as they were and with one player committed to the target. Reported per early lineup and target: how often the target is reached, placement when switching against staying, units to add and drop. |
| Best items and item combinations per champion | Controlled fights: a logged board that fields the champion, only its items changed, against a fixed field of boards of that stage. Single items first, then three-item builds. `jccgym items` restricts the builds to what given components can craft. |

The games behind a report are played by `analysis.player`: the scripted player, or a trained
policy (`analysis.player=policy analysis.policy_checkpoint=...`). The rankings describe that
simulated field, not the live ladder. Forced switches need a scripted player to carry out the
switch, so that section is left out of a policy-played report.

`analysis.reuse_games=true` rebuilds a report from the games already saved in its folder, and
`analysis.reuse_builds=true` keeps its item tests, which are the slow part.

## Configuration

`configs/` is a tree of YAML files. `configs/config.yaml` picks one file per group; a group's
content is mounted at its path (`model/policy` at `model.policy`).

```
configs/
  config.yaml            root: the default option of every group
  runtime/               GPUs, CPU workers, mixed precision
  game/                  dataset, rules, fallback tables (game/tables.yaml, game/tables/*.yaml)
  sim/                   combat constants and assumed values
  tokens/                how states become tokens
  tokens/memory/         what the policy is shown of the past: default (on), off
  env/game, env/duel     rewards and limits of the environments
  model/scorer/          modernbert_{tiny,small,base}
  model/policy/          modernbert_decoder_{tiny,small,base}
  datagen/fights/        fight dataset
  train/scorer, train/imitation
  train/ppo/             default (from scratch), from_pretrained
  selfplay/              who sits in the eight seats
  analysis/              the report
  serve/                 vLLM
  advisor/               the advisor export
  tracking/              wandb (default), none
  experiment/            bundles: smoke, base, large
```

Three kinds of override, in any mix:

```bash
uv run jccgym train-policy model/policy=modernbert_decoder_base   # another file of a group
uv run jccgym train-policy train.ppo.lr=5e-5 selfplay.bot_seats=4 # single values
uv run jccgym train-scorer experiment=smoke                       # a bundle
```

`run_dir` (default `runs/<experiment name>`) is where a run writes everything.

## Models

The defaults are the Transformers classes, trained from scratch on a vocabulary of 2,819 game
tokens (champions, items, traits, augments, hexes, number buckets, actions, and 17 for memory):

- Scorer: `ModernBertForSequenceClassification` with four outputs (win, own units left, enemy
  units left, duration) over `[CLS] stage <a> board [SEP] <b> board [SEP]`.
- Policy: `ModernBertDecoderForCausalLM` over the player's state and memory; the last position
  chooses among 1,818 actions, with illegal ones masked. A value head and a placement head sit
  on the same hidden state.

Three choices make the policy's targets readable from its input instead of memorised
(`configs/tokens/default.yaml`, `configs/model/policy/`):

- `action_markers`: each slot is announced by the token of the action that targets it (a shop
  slot by its buy action, a unit by its sell action, an item by its use action). The output
  layer is tied to the token embeddings, so choosing a target is copying a token in context.
- `unit_detail`: each own unit carries how many like it are held and its traits; each shop
  champion carries how many are held and its traits.
- `factorised_targets`: move and equip actions have two targets and are scored as a sum over
  them, so the 1,739 pairs are not learned one by one.

### Memory

The policy keeps no state between two decisions. What a player remembers is kept by the game
(`Player.memory`, `src/jccgym/game/memory.py`), cloned with it, and written into every input
(`configs/tokens/memory/default.yaml`):

- the last 8 finished rounds, one record each: when, the result, who was fought, health after
  and lost, gold, level, refreshes, experience bought, and the first champions bought;
- the last 3 shops that were refreshed away;
- this round's own actions so far, as the same action tokens the model outputs, each followed
  by the champion or item it touched; they are the last thing before the acting position;
- on each opponent, its seat and how many fights ago it was met (the game avoids an immediate
  rematch).

Because the memory is part of the input, a decision can still be trained, replayed and served
on its own, and another architecture gets it without changes. The price is a longer input:
about 400 tokens instead of 265 (longest seen 555, limit 768).

`tokens/memory=off` gives the input and vocabulary from before memory, token for token; a
checkpoint trained without memory needs it. Recorded pretraining decisions hold token ids, so
`pretrain-policy` refuses a data folder that was recorded with other token settings.

### Other architectures

To use another architecture, register a factory and name it in a config file:

```python
from jccgym.models import register_policy

@register_policy("my_policy")
def build(vocab, n_actions, **cfg):
    return MyPolicy(...)   # trunk(input_ids, attention_mask), action_logits(h), value(h), placement_logits(h)
```

```yaml
# configs/model/policy/my_policy.yaml
name: my_policy
hidden_size: 512
```

`register_scorer` works the same way; the contract is described in `src/jccgym/models/base.py`.
`bag` (a small non-transformer model) is registered for both as an example and for tests.

### Self-play settings that matter

- `train.ppo.target_kl` stops an update once the policy has drifted that far from the one
  that played the games. With `adaptive_lr` (the default) the learning rate is halved after an
  update that was stopped early and raised after one that stayed well inside the target. The
  log line shows `steps used/planned`; a run that keeps using a small part of its steps is
  wasting the games it plays.
- `train.ppo.critic_warmup` trains only the value heads for the first iterations. Use a few
  with `init_from`: the pretrained critic describes the scripted player's games, not the
  policy's own.
- `train.ppo.gamma` and `gae_lambda` apply once per round, not per action. Inside a round
  nothing is discounted; `gae_lambda_action` decides how much of what follows an action is
  credited to it. At 1 (the default, for a critic that starts from nothing) every action of a
  round shares the round's outcome. With a pretrained start, 0.9 was what made self-play
  improve the policy.
- `train/ppo=from_pretrained` bundles the settings for a pretrained start.
- `runtime.gpus` lists the GPUs a run may take: the first trains, the others play the games.

## Environments

```python
from jccgym.envs import JccGameEnv, LineupEnv, FightEvaluator

env = JccGameEnv()                    # PettingZoo parallel API, eight agents
obs, info = env.reset(seed=0)         # obs[agent]: tokens, attention_mask, action_mask
env.state                             # the Game: cloneable, seeded, with a per-round log

lineup = LineupEnv(level=8, stage=4)  # Gymnasium: build a board, reward = fights won against a field
```

`FightEvaluator` runs board-versus-board fights on many processes; `jccgym.game.Game` is the
game itself (`mask`, `act`, `resolve_round`, `clone`).

## Layout

```
src/jccgym/
  data/        the dataset as typed objects
  sim/         the combat simulator (events in game seconds on an 8x7 hex board, no animation)
  content/     effects: skills, items, traits, augments (one registry, one file per group)
  game/        the eight-player game, each player's memory, scripted players
  tokens.py    states and board pairs as token sequences
  envs/        PettingZoo and Gymnasium environments, fight evaluator, game worker pool
  models/      model registry, ModernBERT scorer and decoder policy
  train/       fight data, scorer training, policy pretraining, self-play PPO
  analysis/    the meta report
  serve/       vLLM launcher and client, torch fallbacks
  advisor/     advisor export and its reward function
  tracking.py  wandb runs
  cli.py       the jccgym command
related/       the dataset, its sources and the script that builds it
serving/       the vLLM environment
```

## What has been measured

On this server, with the small models (`modernbert_small`, `modernbert_decoder_small`):

| Part | Result |
|---|---|
| Content | 94 skills, 150 items, 49 traits and 365 augments run in smoke fights without a failure; 400 whole games with natural augment offers finish, and every augment is picked at least once. |
| Scorer | 60,000 simulated board pairs, 6 epochs: the winner of 88% of held-out pairs is predicted (Brier 0.095). Calibration worsens in the last epochs, so this size wants more pairs or fewer epochs. |
| Scorer serving | vLLM returns the same scores as torch (largest difference 0.003) at about 3,900 pairs per second over HTTP. |
| Policy pretraining | 1,500 scripted games, 2 epochs, about 85 minutes on one GPU: 83% of the scripted player's held-out decisions are matched. Buying, selling, levelling, refreshing and passing are matched 89% to 95% of the time, equipping 59%, positioning 39%. |
| Memory in pretraining | Same games and settings without memory: 76.7% (equipping 35%, buying 76%). With teachers of which 70% aim for a hidden trait: 82.9% with memory, 80.4% without. Blanking this round's actions in the memory checkpoint's input drops it from 83.0% to 74.4% (positioning 39% → 17%, equipping 59% → 23%, passing 93% → 63%); blanking the past rounds and shops drops it to 80.3%. Buying stays at 91% with the memory blanked, so the 15 points between the two runs on buying are not explained by memory. |
| Pretrained policy in games | 128 games, four seats against four scripted players: average placement 5.29 played greedily and 5.70 sampled with memory, 5.35 and 5.84 without (noise about ±0.1), against 3.7 and 3.3 for the scripted seats. With memory the policy stops shuffling units: moves are 8% to 13% of its actions instead of 26% (the scripted player: 9%). |
| Self-play from scratch | Against random players, placement improves from about 4.6 to 4.1 in 16 iterations of 64 games (4.5 is parity). Measured before memory was added. |
| Self-play from the pretrained policy | `train/ppo=from_pretrained`, four learner seats against four scripted players, 2 critic-only and 11 updating iterations of 64 games, then the same 128 evaluation games: with memory 4.88 greedy and 5.32 sampled (from 5.29 and 5.70), top-four rate 44%; without memory 5.29 and 5.61 (from 5.35 and 5.84). One run each. |
| Speed | 15 scripted games per second on 12 processes. Self-play without memory: 2,500 to 3,000 decisions per second with three GPUs playing, and half a second per training step of 256 states. One iteration of 64 games on two GPUs and 12 processes: 81 s of play and 144 s of training with memory, 74 s and 107 s without. |
| Report | 2,000 scripted games give 97 ranked lineups. Forced switches (800 games, 4 players, 8 targets) take about 10 minutes and the item tests for 90 champions about 25 minutes on 18 processes. |

The policy is the unfinished part. Self-play improves it, but the runs above are an hour at
most and the policy is still behind the scripted player (4.9 against 4.1 at best), so reports
should be built with `analysis.player=heuristic` until a long run has produced a stronger one.

## Fidelity

- Fights run in game seconds: movement 3.06 hexes per second, attack speed, cast time and the
  30 + 15 second limit keep their proportions. Nothing is animated, so a fight costs a few
  milliseconds.
- All 94 champions, 150 items, 49 traits and 365 augments have an implementation. Roughly 300
  of them carry a note where the official text left something open;
  `uv run jccgym content coverage` counts them; each is the `note=` of its definition in
  `src/jccgym/content/`.
- Values no source publishes are in `configs/sim/default.yaml` under `assumed`.
- Nothing has been checked against recorded real fights.
