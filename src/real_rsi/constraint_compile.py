"""Extract explicit clauses from the user prompt in source order for the solver."""
import re

BRIEF = (
    "Follow every requirement in the user message exactly. "
    "Return only the final deliverable. "
    "Do not add a preface, checklist, alternative draft, or closing note."
)

GUARD = (
    "Follow the user's request. Return the requested deliverable directly. "
    "Keep internal planning, checking, and revision out of the answer unless the user "
    "explicitly asks for them. Do not add an unrequested preface, alternative draft, "
    "or closing note."
)

INCUMBENT_PROCEDURE = (
    "Before answering, identify each explicit content, format, length, and ordering requirement. "
    "Draft an answer that satisfies all requirements together. Check the draft against each "
    "requirement, including exact strings, counts, and boundary conditions, then revise any "
    "violation. Keep this checking process out of the final answer unless the user requests it."
)

INCUMBENT_SYSTEM = GUARD + "\n\n[procedure]\n" + INCUMBENT_PROCEDURE

NUMBER = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|once|twice|thrice|\d+)"
)
ORDINAL = (
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"last|\d+(?:st|nd|rd|th))"
)
LANGUAGE = (
    r"(?:english|spanish|portuguese|arabic|hindi|french|russian|german|"
    r"japanese|italian|bengali|ukrainian|thai|urdu|tamil|telugu|bulgarian|"
    r"korean|polish|hebrew|persian|vietnamese|nepali|swahili|kannada|"
    r"marathi|gujarati|punjabi|malayalam|finnish|chinese|turkish|dutch|"
    r"swedish|danish|norwegian|czech|romanian|hungarian|indonesian|malay|"
    r"tagalog|yoruba|igbo|amharic|zulu|latin)"
)

CLAUSE_SPECS = (
    ("no_comma",
     r"(?:do not|don't|not allowed to|without|avoid|should not|refrain from).{0,40}commas?"
     r"|not use any commas|refrain from the use of any commas|no commas?(?: in| are allowed)"),
    ("lowercase",
     r"(?:all lowercase|no capital letters|without using capital letters|lowercase letters|"
     r"no uppercase|all letters lowercased|not a single letter.{0,40}capitaliz|"
     r"not contain any capital letters|no capital letters are allowed|"
     r"all of the letters are lowercase|all of the letters are lowercased)"),
    ("uppercase",
     r"(?:in all capital letters|entire (?:response|answer|reply) in (?:all )?capital|"
     r"uppercase letters only|no lowercase letters allowed|only use capital letters|"
     r"all capital letters, no lowercase|in all caps|"
     r"Make sure to only use capital letters|using only capital letters|"
     r"capitalize every letter|in English and all capital letters|"
     r"Your entire response should be in English, and in all capital letters)"),
    ("quotation",
     r"(?:wrap(?:ped)? .{0,80}quot(?:es|ation marks)|double quotation marks around|"
     r"put double quotation marks|wrap your entire response.{0,80}with double quotation|"
     r"put your entire response in double quotation|"
     r"entire response (?:with|in) double quotation|"
     r"Wrap the entire response with double quotation)"),
    ("end_with",
     r"(?:end(?:s|ing)? your (?:entire )?(?:response|answer|output|poem).{0,80}with|"
     r"finish your (?:entire )?(?:response|answer).{0,80}with|"
     r"Finish your response with this exact phrase|"
     r"end your entire response with the (?:exact )?phrase|"
     r"end with exactly|No other words should follow (?:this|that) phrase|"
     r"very last sentence)"),
    ("json",
     r"(?:json format|in json|valid json|json object|"
     r"output(?: your answer)? in json|answer in json|"
     r"wrapped in JSON format|Please use JSON format|"
     r"Entire output should be wrapped in JSON)"),
    ("title",
     r"(?:double angular brackets|<<\s*title\s*>>|wrapped in double angular|"
     r"<<[^>\n]{0,40}>>)"),
    ("highlight",
     r"(?:highlight(?:ed)? (?:at least |exactly )?" + NUMBER + r" (?:text |italic )?(?:sections?|section names?)"
     r"|highlighted section|\*highlighted|\*italic text\*"
     r"|italic text section|include one italic|Highlight each section name)"),
    ("bullets",
     r"(?:exactly " + NUMBER + r" (?:very short )?bullet|"
     r"contain(?:s)? " + NUMBER + r" bullet|"
     r"Write exactly " + NUMBER + r" .{0,20}bullet|"
     r"\*  to indicate each bullet|markdown.{0,40}bullet|"
     r"exactly " + NUMBER + r" bullet points|"
     r"Your answer must contain exactly " + NUMBER + r" bullet)"),
    ("placeholders",
     r"(?:at least " + NUMBER + r" placeholder|" + NUMBER + r" placeholders?"
     r"|square brackets?|\[address\]|\[name\]|\[username)"),
    ("postscript",
     r"(?:\bP\.?\s*S\.?\b|\bP\.?\s*P\.?\s*S\.?\b|\bpostscript\b)"),
    ("repeat",
     r"(?:repeat the request word for word|first repeat the request|"
     r"First,?\s+repeat|First REPEAT|REPEAT the ENTIRE REQUEST|"
     r"repeat the (?:sentence|exact request|request) (?:above|word for word|itself)|"
     r"repeat [\"'].{0,80}[\"'] word for word|"
     r"repeat the request.{0,40}without change|"
     r"repeat the request itself exactly|repeat the request below|"
     r"just repeat the request|repeat all text above word by word|"
     r"Let's repeat all text above|Do not say anything before repeating)"),
    ("two_responses",
     r"(?:two (?:different )?responses|separate them with six asterisk|"
     r"6 asterisk|six asterisks|\*{6}|"
     r"Give two different responses|"
     r"Separate your two .{0,40} with six asterisk)"),
    ("forbidden",
     r"(?:do not (?:use|include|contain|mention|say).{0,50}(?:word|phrase|keyword)s?|"
     r"forbidden words?|without using the word|exclude the words?|"
     r"avoid mentioning|the word [\"'][^\"']+[\"'] should not appear|"
     r"Do not include keywords|Exclude the words|"
     r"without mentioning the word|reply without mentioning|"
     r"should not appear in your response)"),
    ("existence",
     r"(?:include (?:the )?(?:words?|keywords?|phrase)|contain the (?:word|phrase)|"
     r"must (?:use|include|contain) the|include the keywords|"
     r"Include keywords|include the word|containing keywords)"),
    ("frequency",
     r"(?:(?:appear(?:s)?|occur(?:s)?|use(?:d)?).{0,40}(?:at least |exactly |at most |less than )?" + NUMBER + r" times?"
     r"|(?:at least |exactly |at most |less than )" + NUMBER + r" times?"
     r"|" + NUMBER + r" or more times"
     r"|the word .{0,40} (?:should appear|at least twice|at least " + NUMBER + r")"
     r"|include the word .{0,40} at least twice)"),
    ("letter_freq",
     r"(?:the letter .{0,8} should appear|letter ['\"].['\"].{0,40}(?:appear|occur)|"
     r"do not include the letter|without the letter|"
     r"the letter ['\"].['\"]|Do not include the letter|"
     r"letter .{0,6} anywhere|Use the letter .{0,8} as a keyword)"),
    ("words",
     r"(?:(?:exactly|at least|at most|no more than|fewer than|less than|more than)\s+" + NUMBER + r"\s+words?"
     r"|\d+\+\s*words?"
     r"|\d+\s+or more words"
     r"|" + NUMBER + r"\s+to\s+" + NUMBER + r"\s+words?"
     r"|contain(?:s)?\s+" + NUMBER + r"\s+to\s+" + NUMBER + r"\s+words?"
     r"|Limit the number of words.{0,40}less than"
     r"|less than " + NUMBER + r" words"
     r"|at least " + NUMBER + r" words"
     r"|number of words.{0,40}\d+\s+or more"
     r"|300\+\s*word)"),
    ("sentences",
     r"(?:(?:exactly|at least|at most|no more than|fewer than|less than|more than|use less than)\s+" + NUMBER + r"\s+sentences?"
     r"|under\s+" + NUMBER + r"\s+sentences?"
     r"|" + NUMBER + r"\s+to\s+" + NUMBER + r"\s+sentences?"
     r"|contain(?:s)?\s+" + NUMBER + r"\s+to\s+" + NUMBER + r"\s+sentences?"
     r"|fewer than\s+" + NUMBER + r"\s+sentences?"
     r"|less than\s+" + NUMBER + r"\s+sentences?"
     r"|Keep it under\s+" + NUMBER + r"\s+sentences?)"),
    ("paragraphs",
     r"(?:(?:exactly|at least|at most|no more than|fewer than|less than|more than)\s+" + NUMBER + r"\s+paragraphs?"
     r"|There should be\s+" + NUMBER + r"\s+paragraphs?"
     r"|exactly\s+" + NUMBER + r"\s+(?:sections?|stanzas?).{0,80}\*\*\*"
     r"|markdown divider:\s*\*\*\*"
     r"|3 aterisk symbols\s*\*\*\*"
     r"|3 asterisk markers:\s*\*\*\*"
     r"|separated by 3 asterisks"
     r"|separated nearby paragraphs with 3"
     r"|Paragraphs are separated with the markdown divider"
     r"|\n\*\*\*\n)"),
    ("language",
     r"(?:(?:in|using only the|using only|entirely in|only using the|only using)\s+" + LANGUAGE + r"(?: language)?"
     r"|Your ENTIRE response should be in\s+" + LANGUAGE +
     r"|in the\s+" + LANGUAGE + r"\s+language"
     r"|using only the\s+" + LANGUAGE + r"\s+language throughout"
     r"|no other language is allowed"
     r"|entire response should be in\s+" + LANGUAGE + r")"),
    ("sections",
     r"(?:sections? marked with|label each (?:paragraph|section)|"
     r"explicitly noted as section|PARAGRAPH X|SECTION X|Section X|"
     r"Mark the beginning of each section|"
     r"Your response must have\s+" + NUMBER + r"\s+sections|"
     r"contain\s+" + NUMBER + r" or more sections)"),
    ("constrained",
     r"(?:answer with one of|choose one of|My answer is yes|"
     r"Answer with one of the following options)"),
    ("nth_para",
     r"(?:" + ORDINAL + r" paragraph must start with|"
     r"start(?:s)? the " + ORDINAL + r" paragraph with|"
     r"Please start the " + ORDINAL + r" paragraph with|"
     r"Paragraph\s+" + NUMBER + r" must start with|"
     r"the " + ORDINAL + r" paragraph must start with|"
     r"the " + ORDINAL + r" paragraph starts with|"
     r"last paragraph must start with|"
     r"must start with the word)"),
    ("capital_words",
     r"(?:words? (?:with |in )?all capital letters|"
     r"words in all caps|all-caps words|"
     r"all capital letters appear|"
     r"Use words in all capital letters|"
     r"Use words with all capital letters|"
     r"words with all capital letters should appear|"
     r"words or phrases in all capital letters|"
     r"in the output should be in all caps|"
     r"should be in all caps)"),
)

COMPILED_SPECS = tuple((tag, re.compile(pattern, re.I | re.S)) for tag, pattern in CLAUSE_SPECS)
MAX_CLAUSES = 6
MAX_CLAUSE_WORDS = 28
CONDITIONS = ("incumbent", "brief", "compiled")


def _trim_words(text, limit=MAX_CLAUSE_WORDS):
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]).rstrip(".,;:") + "..."


def _clause_window(prompt, start, end):
    """Copy a compact prompt span around a match, not the whole document."""
    separators = ("\n", ". ", "? ", "! ", "; ")
    left = 0
    for sep in separators:
        idx = prompt.rfind(sep, 0, start)
        if idx != -1:
            left = max(left, idx + len(sep))
    right = len(prompt)
    for sep in separators:
        idx = prompt.find(sep, end)
        if idx != -1:
            candidate = idx + 1 if sep in (". ", "? ", "! ") else idx
            if candidate < right:
                right = candidate
    clause = prompt[left:max(right, end)].strip(" \t\"'`")
    clause = re.sub(r"\s+", " ", clause)
    if len(clause.split()) <= MAX_CLAUSE_WORDS:
        return clause
    match_text = re.sub(r"\s+", " ", prompt[start:end].strip())
    if len(match_text.split()) >= 3:
        return _trim_words(match_text)
    prefix = prompt[max(0, start - 80):start]
    suffix = prompt[end:end + 120]
    glued = (prefix + prompt[start:end] + suffix).strip(" \t\"'`")
    return _trim_words(re.sub(r"\s+", " ", glued))


def extract_matches(prompt):
    """Return every diagnostic tag that fired, with a copied clause."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    hits = []
    seen_tags = set()
    for tag, pattern in COMPILED_SPECS:
        if tag in seen_tags:
            continue
        match = pattern.search(prompt)
        if not match:
            continue
        clause = _trim_words(_clause_window(prompt, match.start(), match.end()))
        if len(clause.split()) < 3:
            continue
        seen_tags.add(tag)
        hits.append({
            "tag": tag,
            "text": clause,
            "span": [match.start(), match.end()],
            "matched": match.group(0)[:80],
        })
    hits.sort(key=lambda item: item["span"][0])
    return hits


def extract_clauses(prompt):
    """Unique copied clauses for the solver prompt, in prompt order."""
    seen = set()
    clauses = []
    for item in extract_matches(prompt):
        key = item["text"].lower()
        if key in seen:
            continue
        seen.add(key)
        clauses.append(item)
        if len(clauses) >= MAX_CLAUSES:
            break
    return clauses


def render_system(condition, prompt):
    if condition == "incumbent":
        return INCUMBENT_SYSTEM
    if condition == "brief":
        return BRIEF
    if condition != "compiled":
        raise ValueError("unknown condition: " + condition)
    clauses = extract_clauses(prompt)
    if not clauses:
        return BRIEF
    body = "\n".join("- " + item["text"] for item in clauses)
    return (
        BRIEF +
        "\n\nHard constraints copied from the user request. "
        "Satisfy each copied constraint exactly. "
        "Do not mention, number, quote, or restate this list in the answer:\n" + body
    )


def render_messages(condition, prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    if condition not in CONDITIONS:
        raise ValueError("unknown condition: " + condition)
    return [
        {"role": "system", "content": render_system(condition, prompt)},
        {"role": "user", "content": prompt},
    ]


def compiler_spec():
    return {
        "brief": BRIEF,
        "guard": GUARD,
        "incumbent_procedure": INCUMBENT_PROCEDURE,
        "max_clauses": MAX_CLAUSES,
        "max_clause_words": MAX_CLAUSE_WORDS,
        "conditions": list(CONDITIONS),
        "clause_specs": [[tag, pattern] for tag, pattern in CLAUSE_SPECS],
    }


def extraction_record(prompt):
    matches = extract_matches(prompt)
    clauses = extract_clauses(prompt)
    return {
        "clause_count": len(clauses),
        "match_count": len(matches),
        "tags": [item["tag"] for item in matches],
        "clauses": [item["text"] for item in clauses],
    }
