# MP2 · Mini-RAG
> *Mini Project 2 · Week 9 deliverable · ~5-6 hours over 2-3 sittings.
> A standalone end-to-end RAG build that mirrors the capstone's core loop
> at small scale, on a corpus that is NOT the capstone's.*

# MP2 Reflection

## What worked
The retrieval pipeline successfully identified the correct source document for all 5 questions. The source-match score was 5/5 (100%) which showed that the chunking, embedding, and Qdrant retrieval process was effective at locating the relevant Sherlock Holmes corpus stories.

## What didn't work
The answer evaluation produced very low fact-matching scores. Q1 matched only 1/5 expected facts, while Q2–Q5 matched 0 facts. This suggests that although retrieval found the correct documents, the generated answers did not include the expected facts in the exact wording required by the validator. The matching criteria seems to be too strict.

## What I'd change
I would definitely like to improve the answer generation prompt to ensure that responses address every part of the question and explicitly include important factual details. I would also replace exact substring matching with a more generic mechanism of evaluation so that factually correct answers are recognised even when the prompts use different wording.

## One surprise
Despite poor fact matching how was the RAG able to 100% source matching. This shows that retrieving the correct document and generating a complete and accurate answer are two different challenges in a RAG system. Good retrieval alone does not guarantee a good final answer.