# Mixed-data audit for the 100M-parameter pilot

25 October 2026. Counted every raw training text with local BrahmicTokenizer-131K. No training, dataset modification or downloads.

## Exact current mixture

29,254 training documents; 29,566,764 content tokens. Boundaries/padding excluded; previous assistant-only masks not reconstructed. Domain/language/source categories below use existing metadata, not independent semantic labels.

| Lane | Brahmic content tokens | Share |
|---|---:|---:|
| general | 10,748,686 | 36.35% |
| code | 5,859,142 | 19.82% |
| science_math | 4,324,514 | 14.63% |
| indic | 2,962,124 | 10.02% |
| long_context | 2,846,227 | 9.63% |
| agentic | 2,396,172 | 8.10% |
| reasoning | 429,899 | 1.45% |

## Coverage and limitations

- General text is present: FineWeb-Edu, English Wikipedia and Cosmopedia. The long_context lane is English Wikipedia, not a separate subject. All Wikipedia sources together contribute about 26.02% of the full mix.
- Code is present but all 5,859,142 tokens in the code lane are labeled Python. This does not establish C/C++/Java/JS/Go coverage. Other lanes may contain snippets; they are not a substitute for a verified multilingual code pool.
- Indic is present: 2,886,044 tokens labeled Hindi and 76,080 labeled multilingual-indic. Strong coverage of other Indic languages is not established. Broad tokenizer vocabulary is not evidence of broad language training coverage.
- Science/math lane is entirely sourced from openwebmath_science_math. Math is present; a dedicated, balanced physics/chemistry/biology/engineering collection is not established. Some science may occur in Wikipedia/general text.
- Reasoning is GSM8K training data, not a broad reasoning collection. Record its use when evaluating on that benchmark; leave benchmark test splits excluded and do not label training-split use a test leak automatically.
- Agentic/function-calling content is 8.10%. This is not required for the first base-pretraining harness; keeping it as a separate later phase simplifies objective and formatting choices.
- Hindi sources include 1,200,667 verified-source tokens, 969,923 synthetic-source tokens and 715,454 unverified-source tokens. These are source labels, not fresh quality judgments. Inspect representative examples and sample diversity.
- Multilingual translated subset has cc-by-nc-4.0 metadata (76,080 tokens). Preserve that provenance and explicitly select eligible sources for the intended release; no blanket licence clearance is claimed.

## Split checks

No exact original-text hashes or existing group IDs overlap between train and validation. All 29,254 train text hashes are unique. This does not establish absence of near duplicates, paraphrases, cross-source overlap or external benchmark contamination. Validation remains separate (2,940,398 Brahmic content tokens).

## Suggested next step

For the first reproducibility test, retain the existing pool or choose a clearly recorded base-pretraining subset; no new domain is mandatory for getting the harness working. If agentic/reasoning/translated subsets are excluded, recompute the training count and normalize the remaining shares rather than calling the result 29.57M. Preserve prior loss policies until an explicit new objective is chosen.

Before expanding to 100M training tokens: decide target Indic languages and code languages; add specifically missing languages/domains rather than simply repeating the current documents. A general English/Hindi/Python pilot needs less breadth than a multilingual capstone proxy. Keep fixed stratified validation and report per-domain loss. Any curriculum weights must be written explicitly; the present natural mixture is not automatically the earlier cohort curriculum.

## Language metadata

| Label | Tokens | Share |
|---|---:|---:|
| en | 20,745,498 | 70.17% |
| python | 5,859,142 | 19.82% |
| hi | 2,886,044 | 9.76% |
| multilingual-indic | 76,080 | 0.26% |
