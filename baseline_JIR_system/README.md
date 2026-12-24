- docker build .
- docker run -d -p 127.0.0.1:9200:9200 <HASH>
- python3 index_opensearch.py (takes ~ 1 hour)
- python3 run_baseline --gemini_key <GEMINI_KEY> --ref_only true


# download knowledge_bases from Hugging Face first
# set the server address in run_baseline_stream.py if it is not localhost