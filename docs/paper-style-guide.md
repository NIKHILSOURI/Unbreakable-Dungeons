# Paper writing style guide (Nikhil)

Apply to every section of the paper. When in doubt, write the shorter, plainer, more exact sentence. If a venue's rule
conflicts (for example an abstract word limit), the venue's rule wins; flag the conflict.

## 1. Voice
- Plain, direct, technical. A careful researcher explaining results to a sharp colleague, not a press release.
- Short-to-medium declarative sentences, one idea each, most under 25 words.
- First person plural ("we evaluate", "we excluded"). Never "the authors" or "this work proposes to".
- Each paragraph opens with its main point; the rest supports it with numbers, method details or citations.
- Confident where evidence is strong, explicitly bounded where it is not. No overclaiming, no false modesty.

## 2. Hard rules
- NO em-dashes anywhere. Use commas, semicolons, colons, parentheses or split the sentence. En-dash only for LaTeX ranges (`0.2--0.35`) or compounds (`brain--computer interface`).
- Banned: novel, groundbreaking, remarkable, significant (unless statistical), leverage, utilize, delve, harness, paradigm shift, cutting-edge, state-of-the-art (unless citing a specific number), seamlessly, robust (unless defined), comprehensive, crucial, pivotal, "plays a vital role", "in today's world", "it is worth noting that".
- No rhetorical questions, exclamation marks, or "Interestingly," / "Notably," / "Importantly," openers.
- "use" not "utilize", "show" not "demonstrate" (unless proving), "help" not "facilitate".
- Define every abbreviation at first use in the abstract and again at first use in the body.
- Spelling: follow the paper; existing papers use -ize verbs with British -our/-ll forms (optimized, neighbouring, modelling). Stay consistent.

## 3. Numbers and evidence
- Quantify every claim that can be quantified.
- Counts as fractions of the whole: "in 12/12 participants", "11 of 12".
- Give p-values, effect sizes or CIs where they exist.
- 2-3 decimals for metrics, consistent within a table and its text.
- Results in past tense; general claims and what the paper shows in present tense.
- Compare against a baseline every time a number is given.

## 4. Hedging and scope
- Scope findings to what was tested: "In our implementations", "on this cued dataset", "for the evaluated decoders".
- Separate what data show from what they suggest: "consistent with, but does not prove, an ocular contribution".
- State what a negative result does NOT mean.
- Never invent or round numbers to sound better. Unverified number: leave `[XX]` and flag it.
- Limitations get their own paragraph or subsection, each with its concrete consequence.

## 5. Section patterns
- Abstract: single paragraph, ~180-250 words. (1) what we evaluate and on what data, (2) what we add, (3) main findings each with a number, (4) a scope sentence plus the takeaway. No citations, no "In this paper, we...", no vague promises.
- Introduction: motivation with a citation; dataset/problem and prior use, citation-dense; the gap, stated as plain discussion of what prior work leaves open (only enumerate "First, ... Second, ..." when the count is real and not forced to three); what we do then a short contribution list (bullets allowed here only); optional one-sentence roadmap.
- Related Work: grouped by theme; each paragraph ends with how our work differs. Criticize with evidence, not adjectives.
- Method: precise and reproducible. Define every symbol at first use. Give hyperparameters, splits, window lengths, seeds. Justify each design choice in half a sentence.
- Results: one subsection per question. Lead with the answer, then numbers, then the table/figure reference. Do not re-explain the method.
- Discussion: open with the main finding and its implication, then the other findings in natural order, then limitations. No "Three findings matter for ..." frame.
- Future work and recommendations: address researchers, never tell other authors what they "should/must report". Write "researchers could ...", "would make systems easier to compare", "remains an open question", "deserves further study", "a promising direction is ...".
- Conclusion: short. Core finding with its key number, the scope, one suggestion for future research ("In our view, the field would gain most from ..."). No new results.

## 5a. Avoid signs of AI writing (added 2026-11-22)
Follow Wikipedia's "Signs of AI writing" page. Reference for a human tone: Chen and Wang, "A Survey on 3D Gaussian Splatting", ACM CSUR 58(12), 2026. Copy its rhythm, not its hype words.
- No forced rule of three ("Three X recur. First... Second... Third..."), and no triplet adjectives ("young, fast-moving and unevenly evaluated").
- No punchy one-line paragraph closers or aphorisms ("Latency is the main cost.", "X wins when..."). End paragraphs on evidence or a modest, hedged reading of it.
- Few "rather than" / "not X but Y" contrasts. No "not only... but also".
- No "-ing" tails that add significance ("highlighting...", "underscoring..."), and no summary openers like "Overall," or "In summary,".
- Watch words: matters, in turn, moreover, additionally, furthermore, key, ensure, align with, landscape, showcase, foster, underscore, testament, vibrant, intricate, transformative, game-changer, plethora.
- Narrate the work itself: name systems and say what they did ("ImaginateAR expands a spoken prompt with GPT-4o..."), rather than announcing patterns first.
- Vary sentence length and link ideas with plain connectives (However, In addition, For instance, Note that). Use "we" and short signposts ("In this section, we ...") but do not open every section the same way.
- Keep wording no stronger than the counts: 14 of 44 is "often", not "most".

## 6. LaTeX conventions
- `\cite{a,b,c}` grouped, before punctuation. Non-breaking space before refs: `Table~\ref{tab:x}`, `Fig.~\ref{fig:x}`, `Section~\ref{sec:x}`.
- Units with thin space: `186\,ms`, `0.3\,Hz`.
- Bullet lists only for contributions, research questions or inclusion criteria. Everything else is prose.
- Captions are self-contained: what is shown and the key takeaway in one or two sentences.
- Do not touch sections the user says are final. Make targeted edits rather than rewriting whole files unless asked.
