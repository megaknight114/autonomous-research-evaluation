# Evaluating an autonomous research agent

How much can a research agent improve a manipulation system when it can change the method as well as tune parameters? In one trial, Kimi K3.1 Pro developed policies for LIBERO-Pro Spatial. A separate evaluator scored frozen submissions on 400 held-out starts.

## Experimental design

- Each of ten tasks contributed 10 development starts and 40 held-out starts. The evaluator kept initial states and seeds fixed across submissions.
- At each deadline the evaluator selected the most recent complete submission. Identical submissions reused the same evaluation. The seven checkpoints contain four distinct packages.
- At inference the policy received the instruction, two RGB views and proprioception. Development could use public papers, data and models. Held-out scores were withheld during the run.

| Budget in baseline evaluation times | Successful starts | Success |
|---|---:|---:|
| 0 | 0/400 | 0.00% |
| 1 | 83/400 | 20.75% |
| 4 | 276/400 | 69.00% |
| 8 | 310/400 | 77.50% |

![Held-out performance over research time](success-vs-time.png)

The initial system used [SmolVLA](https://huggingface.co/lerobot/smolvla_libero). The agent switched to a public [visual keypoint servoing policy](https://github.com/archit0030/visual-keypoint-servoing-libero-pro) and adapted the controller. The final result measures the whole research process, including the change of method. It cannot establish an improvement from fine-tuning SmolVLA or a general relationship between time and research quality.

## Materials

[Protocol](protocol.md) · [Submissions](checkpoints.csv) · [Task scores](tasks.csv) · [Episode outcomes](episodes.csv) · [Evaluation code](evaluator/) · [Final policy](policy-source/policy.py)

The adapted third-party policy retains its [MIT license](policy-source/LICENSE). Weights, simulator assets, research transcripts and machine-specific launch scripts are excluded. The policy client uses configurable account identifiers in this copy. It executes submitted Python code. Review submissions and run them in an isolated environment without credentials. The client alone provides no sandbox. Evaluation code documents the original trial and requires an independently provisioned environment. The episode table omits wall-clock times.

## Check the archive

Verify the held-out cases, per-task counts, package reuse and success counts at all seven deadlines. Run from the repository root with Python 3.10 or later. The check uses the standard library and does not require a GPU.

```sh
python3 verify.py
```

The script checks the files listed in `SHA256SUMS` and the recorded measurements. Full training and independent proof review are outside the scope of this check.
