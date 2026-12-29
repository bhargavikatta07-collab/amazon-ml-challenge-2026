# Business Entity Resolution (Amazon ML Challenge 2026)

Finding which records from three noisy data sources refer to the same real-world business, at a scale of over 10 million records.

## The problem

Business data arrives from three independent sources with no shared ID. Names and addresses contain typos, abbreviations, legal suffix differences and different scripts. For every business in Source 1 (the reference), the task is to find all matching records in Sources 2 and 3. There may be none, one or many.

Submissions are scored with **macro F0.5**, which weights precision more than recall: wrongly merging two businesses costs more than missing a link.

| Split | Source 1 | Source 2 | Source 3 | Countries |
|---|---|---|---|---|
| Train | 2,206,821 | 5,034,616 | 5,285,603 | US, India |
| Test | 1,732,544 | 4,887,273 | 5,082,316 | US, India, France |

France appears only in the test data, so the pipeline must generalise to an unseen country.

## Approach

Comparing every pair would mean trillions of comparisons, so the solution works in stages.

1. **Text cleaning:** lowercasing, expanding abbreviations (`pvt` to `private`, `rd` to `road`), removing Latin accents while preserving Devanagari script, and stripping punctuation.
2. **Blocking (candidate generation):** an inverted index from words to records. Very common words (in more than 5,000 records) are dropped, and candidates sharing rarer words score higher. The top 30 are kept for each business.
3. **Features:** Jaccard word similarity of the names and of the addresses.
4. **Model:** a LightGBM classifier (100 trees, maximum depth 6).
5. **Threshold:** pairs with a match probability of 0.4 or more are accepted, chosen by macro F0.5 on a 15% validation split.

## Results

| Measure | Value |
|---|---|
| Validation macro F0.5 (main pipeline, threshold 0.4) | **0.514** |
| Test entities with at least one predicted match | 1,295,133 of 1,732,544 |
| Output format checks written in the notebook | Passed |

A later experiment used a larger candidate set (up to 60, from name words only) and reached a **pair-level** F0.5 of 0.85 at threshold 0.7. This is not comparable with the score above: it does not average per business and does not count matches that blocking missed.

## What we learned

- **Blocking limits the score.** With 30 candidates, about 31% of businesses that had matches got none of them into the candidate set (measured on 100,000 training records).
- **Memory and disk matter.** Writing up to 500 candidates per business projected to about 13 GB, so the candidate lists had to be cut down.
- **A per-token cap made blocking practical.** Reading at most 300 records per word let candidate generation run over all 2.2 million training businesses in about 20 minutes.
- **Cleaning can damage text.** Accent removal had to skip Devanagari names.

## Future improvements

- Add character-level and edit-distance features (for example with RapidFuzz) to handle typos.
- Use character n-grams or embeddings in blocking to raise recall.
- Evaluate every experiment with the same per-business macro F0.5.

## Tech stack

Python, pandas, NumPy, LightGBM, scikit-learn, Kaggle Notebooks (CPU)

## How to run

1. Upload `amazon-ml-challenge-ipynb.ipynb` to Kaggle.
2. Attach the challenge dataset. It is not included in this repository.
3. Update the file paths in the notebook to match your dataset location.
4. Run the cells for the main pipeline in order. The full work took about 1 hour.

The notebook is an exploratory record: it also contains diagnostics, experiments and some incomplete cells, so "Run All" is not expected to work without cleanup.

## Team

| Member | Role | Responsibilities |
|---|---|---|
| Bhargavi Katta | Team Leader and ML Pipeline Lead | Led project planning, integrated the end-to-end pipeline, trained the LightGBM matching model and managed the final submission |
| Vijaya Undru | Data Preprocessing Engineer | Explored the three data sources and built text cleaning for names and addresses, including Devanagari and accented text |
| Tejaswini Jetti | Candidate Generation Engineer | Designed the inverted-index blocking, ran candidate limit experiments and analysed recall |
| Praveen Kumar Petla | Features, Testing and Evaluation | Created name and address similarity features, tuned the decision threshold on a validation split and tested output files against the submission rules |
