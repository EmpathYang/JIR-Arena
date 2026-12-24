# JIR-Arena

> Code for the paper [JIR-Arena: A Preliminary Analysis of LLM-Simulated Information Needs for Just-in-time Information Recommendation](https://arxiv.org/abs/2505.13550).

Just-in-time Information Recommendation (JIR) delivers relevant information at the moment users need it, during activities such as learning, work, and social interactions. We formally define the JIR task and its evaluation metrics, and present a preliminary analysis of whether large language models (LLMs) can simulate the information needs that evaluating a JIR system requires.

JIR-Arena is a multimodal dataset of 34 lectures and conference talks with LLM-simulated information needs and a small sample of human-annotated needs. It supports evaluating whether JIR systems i) infer information needs, ii) provide timely and relevant recommendations, and iii) avoid irrelevant content. On nine scenes annotated by four people, the simulated needs cover 28% of the human needs. Scores on JIR-Arena measure agreement with simulated needs; they do not measure how often a system anticipates the questions of individual users.

## Contents

| Path | Content |
|---|---|
| `user_information_need_simulation/`, `prompts/`, `script.sh` | Simulation of information needs with LLMs |
| `information_retrieval/`, `web_scraper/` | Completion of JIR instances through information retrieval |
| `baseline_JIR_system/` | Baseline JIR systems |
| `evaluation/` | Evaluation metrics |
| `data/scene_metainfo/` | Metadata of the 34 scenes |
| `data/transcripts/`, `data/narratives/` | Video transcripts and narratives |
| `data/benchmark_ground_truth/` | Information needs with graded reference documents |
| `data/baseline_runs/` | Evaluation results of the four baseline systems on each scene |

The knowledge bases for the information retrieval stage are on [Hugging Face](https://huggingface.co/datasets/EmpathYang/JIR-Arena). The papers and the textbook are given as links in `knowledge_bases/sources.jsonl`; their text is not redistributed, and quotes from them are left empty in `llm_quality_check`. The evaluation does not use these fields.

## Evaluation

```bash
pip install -r requirements.txt
python evaluation/evaluate.py \
    --evaluation_input_dir <predictions> \
    --evaluation_output_dir <results> \
    --evaluation_ground_truth_dir data/benchmark_ground_truth
python evaluation/summary_statistics.py --evaluation_output_dir <results>
```

The scripts read the predictions of each system from `<predictions>_<model>/<youtube_id>.json` and write the scores to `<results>_<model>/<youtube_id>.json`, where `<model>` is `gpt-4o`, `DeepSeek-V3-0324`, `claude-3-7`, or `gemini`.

- **Matching**: a prediction matches a ground truth need when their time intervals overlap, after extending the ground truth interval by 5 seconds on both sides, and the cosine similarity of the two questions is at least 0.55.
- **Relevance**: standard nDCG@10 over the reference documents of the matched predictions, ordered by similarity to the ground truth need. Documents without a grade count as 0.
- **Timeliness**: a Gaussian kernel with a standard deviation of 10 seconds, with weight 0.9 on the start time and 0.1 on the end time.

Relevance and timeliness are averaged over the matched needs with equal weights, and all scores are averaged over scenes weighted by duration.

| Model | Recall | Precision | Relevance | Start | End | Timeliness |
|---|---|---|---|---|---|---|
| GPT-4o | 0.406 | 0.694 | 0.137 | 0.752 | 0.545 | 0.731 |
| DeepSeek-V3 | 0.396 | 0.716 | 0.130 | 0.737 | 0.548 | 0.719 |
| Claude 3.7 Sonnet | 0.327 | 0.697 | 0.143 | 0.677 | 0.546 | 0.664 |
| Gemini 2.0 Flash | 0.429 | 0.694 | 0.131 | 0.754 | 0.573 | 0.736 |

## Citation

```bibtex
@article{yang2025jirarena,
  title   = {JIR-Arena: A Preliminary Analysis of LLM-Simulated Information Needs for Just-in-time Information Recommendation},
  author  = {Yang, Ke and Ros, Kevin and Senthil Kumar, Shankar Kumar and Zhai, ChengXiang},
  journal = {arXiv preprint arXiv:2505.13550},
  year    = {2025}
}
```
