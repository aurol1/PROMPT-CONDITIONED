"""Executable task families with reference outputs and disjoint in- and out-of-distribution splits."""

import csv
import io
import json
import posixpath
import random
import re
import statistics
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, parse_qsl, unquote, unquote_plus, urlencode, urlsplit


SPLITS = ("train", "gate", "test_id", "test_ood")
SKILLS = (
    "normalize_text", "parse_csv_record", "sum_even_integers", "stable_sort_records",
    "parse_calendar_date", "query_values", "merge_closed_intervals",
    "deduplicate_caseless", "normalize_posix_path", "numeric_median",
)


@dataclass(frozen=True)
class Case:
    case_id: str
    family: int
    payload: Any
    expected: Any

    @property
    def skill(self) -> int:
        return self.family


def _ref_normalize(value):
    return " ".join(value.split()).casefold()


def _ref_csv(value):
    return tuple(next(csv.reader(io.StringIO(value), strict=True)))


def _ref_even(value):
    total = 0
    for number in value:
        if number % 2 == 0:
            total += number
    return total


def _ref_sort(value):
    # Sort by integer priority only; original order breaks ties.
    return tuple(sorted(value, key=lambda item: item[1]))


def _ref_date(value):
    patterns = ((r"[0-9]{4}-[0-9]{2}-[0-9]{2}", "%Y-%m-%d"),
                (r"[0-9]{2}/[0-9]{2}/[0-9]{4}", "%d/%m/%Y"),
                (r"[0-9]{8}", "%Y%m%d"))
    for pattern, fmt in patterns:
        if re.fullmatch(pattern, value):
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                return None
    return None


def _ref_query(value):
    url, key = value
    return tuple(parse_qs(urlsplit(url).query, keep_blank_values=True).get(key, []))


def _ref_intervals(value):
    normalized = sorted((min(a, b), max(a, b)) for a, b in value)
    answer = []
    for start, end in normalized:
        if answer and start <= answer[-1][1]:
            answer[-1] = (answer[-1][0], max(answer[-1][1], end))
        else:
            answer.append((start, end))
    return tuple(answer)


def _ref_dedupe(value):
    seen, result = set(), []
    for text in value:
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            result.append(text)
    return tuple(result)


def _ref_path(value):
    return posixpath.normpath(value)


def _ref_median(value):
    return statistics.median(value)


REFERENCES = (_ref_normalize, _ref_csv, _ref_even, _ref_sort, _ref_date,
              _ref_query, _ref_intervals, _ref_dedupe, _ref_path, _ref_median)


def _text_strip_lower(x):
    return x.strip().lower()


def _text_lower(x):
    return " ".join(x.split()).lower()


def _text_ascii(x):
    return re.sub(r" +", " ", x.strip(" ")).casefold()


def _text_punctuation(x):
    return " ".join(re.sub(r"[^\w\s]", "", x).split()).casefold()


def _text_complete(x):
    words = re.findall(r"\S+", x)
    return " ".join(word.casefold() for word in words)


def _csv_split(x):
    return tuple(x.split(","))


def _csv_space(x):
    return tuple(next(csv.reader([x], skipinitialspace=True)))


def _csv_strip(x):
    return tuple(item.strip() for item in next(csv.reader([x])))


def _csv_quote(x):
    return tuple(item.replace('"', "") for item in x.split(","))


def _csv_complete(x):
    reader = csv.reader([x], delimiter=",", quotechar='"', doublequote=True)
    return tuple(next(reader))


def _even_positive(x):
    return sum(n for n in x if n >= 0 and n % 2 == 0)


def _even_odd(x):
    return sum(n for n in x if n % 2)


def _even_all(x):
    return sum(x)


def _even_unique(x):
    return sum(n for n in set(x) if n % 2 == 0)


def _even_complete(x):
    return sum(filter(lambda n: (n & 1) == 0, x))


def _sort_lexical(x):
    return tuple(sorted(x, key=lambda item: str(item[1])))


def _sort_reverse(x):
    return tuple(sorted(x, key=lambda item: item[1], reverse=True))


def _sort_label_ties(x):
    return tuple(sorted(x, key=lambda item: (item[1], item[0])))


def _sort_unique(x):
    by_priority = {item[1]: item for item in x}
    return tuple(by_priority[k] for k in sorted(by_priority))


def _sort_complete(x):
    return tuple(item for _, _, item in sorted((item[1], i, item) for i, item in enumerate(x)))


def _parse_date_parts(x, american=False):
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", x):
        y, m, d = map(int, x.split("-"))
    elif re.fullmatch(r"[0-9]{2}/[0-9]{2}/[0-9]{4}", x):
        a, b, y = map(int, x.split("/"))
        m, d = (a, b) if american else (b, a)
    elif re.fullmatch(r"[0-9]{8}", x):
        y, m, d = int(x[:4]), int(x[4:6]), int(x[6:])
    else:
        return None
    return y, m, d


def _date_iso(x):
    try:
        return date.fromisoformat(x).isoformat() if "-" in x else None
    except ValueError:
        return None


def _date_american(x):
    parts = _parse_date_parts(x, american=True)
    try:
        return date(*parts).isoformat() if parts else None
    except ValueError:
        return None


def _date_rollover(x):
    parts = _parse_date_parts(x)
    try:
        return (date(parts[0], parts[1], 1) + timedelta(days=parts[2] - 1)).isoformat() if parts else None
    except (ValueError, OverflowError):
        return None


def _date_trim(x):
    return _date_complete(x.strip())


def _date_complete(x):
    parts = _parse_date_parts(x)
    if parts is None:
        return None
    try:
        return date(*parts).isoformat()
    except ValueError:
        return None


def _query_raw(x):
    url, key = x
    result = []
    for part in urlsplit(url).query.split("&"):
        k, _, v = part.partition("=")
        if k == key:
            result.append(v)
    return tuple(result)


def _query_last(x):
    url, key = x
    values = dict(parse_qsl(urlsplit(url).query, keep_blank_values=True))
    return (values[key],) if key in values else ()


def _query_nonempty(x):
    url, key = x
    return tuple(value for k, value in parse_qsl(urlsplit(url).query) if k == key)


def _query_no_plus(x):
    url, key = x
    result = []
    for part in urlsplit(url).query.split("&"):
        k, _, v = part.partition("=")
        if unquote(k) == key:
            result.append(unquote(v))
    return tuple(result)


def _query_complete(x):
    url, key = x
    return tuple(value for k, value in parse_qsl(urlsplit(url).query, keep_blank_values=True) if k == key)


def _merge_impl(x, touching=True, ordered=True, widen=True, normalize=True):
    intervals = [(min(a, b), max(a, b)) if normalize else (a, b) for a, b in x]
    if ordered:
        intervals.sort()
    result = []
    for a, b in intervals:
        overlap = bool(result) and (a <= result[-1][1] if touching else a < result[-1][1])
        if overlap:
            result[-1] = (result[-1][0], max(result[-1][1], b) if widen else b)
        else:
            result.append((a, b))
    return tuple(result)


def _merge_open(x):
    return _merge_impl(x, touching=False)


def _merge_unsorted(x):
    return _merge_impl(x, ordered=False)


def _merge_shrink(x):
    return _merge_impl(x, widen=False)


def _merge_endpoints(x):
    return _merge_impl(x, normalize=False)


def _merge_complete(x):
    return _merge_impl(x)


def _dedupe_exact(x):
    return tuple(dict.fromkeys(x))


def _dedupe_last(x):
    return tuple(dict((item.casefold(), item) for item in x).values())


def _dedupe_lower(x):
    result = {}
    for item in x:
        result.setdefault(item.lower(), item)
    return tuple(result.values())


def _dedupe_sorted(x):
    return tuple(sorted(_dedupe_complete(x), key=str.casefold))


def _dedupe_complete(x):
    result = {}
    for item in x:
        result.setdefault(item.casefold(), item)
    return tuple(result.values())


def _path_collapse(x):
    return re.sub(r"/+", "/", x) or "."


def _path_drop_dot(x):
    prefix = "/" if x.startswith("/") else ""
    return prefix + "/".join(p for p in x.split("/") if p and p != ".") or "."


def _path_stack(x):
    parts = []
    for part in x.split("/"):
        if part == "..":
            if parts:
                parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return ("/" if x.startswith("/") else "") + "/".join(parts) or "."


def _path_pure(x):
    return str(PurePosixPath(x))


def _path_complete(x):
    initial = 2 if x.startswith("//") and not x.startswith("///") else int(x.startswith("/"))
    parts = []
    for part in x.split("/"):
        if part in ("", "."):
            continue
        if part != ".." or (not initial and not parts) or (parts and parts[-1] == ".."):
            parts.append(part)
        elif parts:
            parts.pop()
    return ("/" * initial + "/".join(parts)) or "."


def _median_upper(x):
    return sorted(x)[len(x) // 2]


def _median_lower(x):
    return sorted(x)[(len(x) - 1) // 2]


def _median_mean(x):
    return sum(x) / len(x)


def _median_unique(x):
    return statistics.median(set(x))


def _median_complete(x):
    ordered = sorted(x)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


_CANDIDATES = (
    (_text_strip_lower, _text_lower, _text_ascii, _text_punctuation, _text_complete),
    (_csv_split, _csv_space, _csv_strip, _csv_quote, _csv_complete),
    (_even_positive, _even_odd, _even_all, _even_unique, _even_complete),
    (_sort_lexical, _sort_reverse, _sort_label_ties, _sort_unique, _sort_complete),
    (_date_iso, _date_american, _date_rollover, _date_trim, _date_complete),
    (_query_raw, _query_last, _query_nonempty, _query_no_plus, _query_complete),
    (_merge_open, _merge_unsorted, _merge_shrink, _merge_endpoints, _merge_complete),
    (_dedupe_exact, _dedupe_last, _dedupe_lower, _dedupe_sorted, _dedupe_complete),
    (_path_collapse, _path_drop_dot, _path_stack, _path_pure, _path_complete),
    (_median_upper, _median_lower, _median_mean, _median_unique, _median_complete),
)
# Disabling a skill runs its fixed fallback implementation.
_FALLBACKS = tuple(functions[0] for functions in _CANDIDATES)


def _payload(family, rng, ood):
    token = "p{:09d}".format(rng.randrange(10 ** 9))
    if family == 0:
        words = [token, rng.choice(("Alpha", "BETA", "it's", "a-b")), "Gamma"]
        if ood:
            words += [rng.choice(("Straße", "İSTANBUL", "ﬃ", "Σίσυφος"))]
            return rng.choice(("\u00a0", "\u2003")) + rng.choice(("\u2003", "\u00a0\t")).join(words)
        return rng.choice(("", " ", "\t")) + rng.choice((" ", "  ", "\t", "\n")).join(words) + " "
    if family == 1:
        fields = [token, rng.choice(("red", " blue", "green ", "a,b", 'a"b', ""))]
        if ood:
            fields += [rng.choice(('"quoted,field"', ' "two" ', "a,b,c", "")), "", ""]
        else:
            fields += [rng.choice(("cat", " dog ", "", "x,y"))]
        stream = io.StringIO()
        csv.writer(stream, lineterminator="").writerow(fields)
        return stream.getvalue()
    if family == 2:
        scale = 10 ** 12 if ood else 100
        numbers = [rng.randrange(-scale, scale) for _ in range(rng.randrange(3, 10))]
        if ood:
            numbers += [numbers[0], -2 * rng.randrange(1, 100), 0]
        elif rng.random() < 0.3:
            numbers.append(numbers[0])
        return tuple(numbers)
    if family == 3:
        priorities = (-100, -10, -1, 0, 10, 100) if ood else tuple(range(10))
        return tuple((token + chr(122 - i), rng.choice(priorities)) for i in range(rng.randrange(3, 9)))
    if family == 4:
        year = rng.randrange(1000, 9999)
        if ood:
            mode = rng.randrange(5)
            if mode == 0:
                return " {}-{:02d}-{:02d} ".format(year, rng.randrange(1, 13), rng.randrange(1, 29))
            if mode == 1:
                return "{}-{}-{}".format(year, rng.randrange(1, 10), rng.randrange(1, 10))
            if mode == 2:
                return "{}/02/{}".format(rng.choice((29, 30, 31)), year)
            if mode == 3:
                return "{}-{:02d}-{:02d}".format(year, rng.choice((0, 13, 19)), rng.randrange(1, 29))
            return "{}-{:02d}-00".format(year, rng.randrange(1, 13))
        point = date(year, rng.randrange(1, 13), rng.randrange(1, 29))
        return point.strftime(rng.choice(("%Y-%m-%d", "%d/%m/%Y", "%Y%m%d")))
    if family == 5:
        key = "q" if not ood else rng.choice(("a b", "naïve", "q+", "a&b"))
        values = [token, rng.choice(("a b", "hello", "", "x+y"))]
        if ood:
            values += [rng.choice(("中文 & /", "é+ß", "", "a=b?c")), ""]
        pairs = [(key, value) for value in values] + [("other", "ignore")]
        rng.shuffle(pairs)
        return "https://example.invalid/search?" + urlencode(pairs) + "#fragment", key
    if family == 6:
        origin = rng.randrange(-10 ** 6, 10 ** 6)
        pairs = [(origin, origin + rng.randrange(3, 10)), (origin + 1, origin + 2)]
        pairs += [(origin + 20, origin + 25), (origin + 25, origin + 30)]
        if ood:
            pairs = [(b, a) if i % 2 == 0 else (a, b) for i, (a, b) in enumerate(pairs)]
            pairs += [(origin + 40, origin + 40)]
        rng.shuffle(pairs)
        return tuple(pairs)
    if family == 7:
        a, b = ("Straße", "STRASSE") if ood else ("Alpha", "ALPHA")
        if ood and rng.random() < 0.5:
            a, b = "ﬃ", "FFI"
        values = [token, a, b, "zebra", "ZEBRA", a]
        rng.shuffle(values)
        return tuple(values)
    if family == 8:
        choices = ("../{}/../../leaf", "//host/{}/../leaf", "../../../{}/..", "///{}/../../leaf") if ood else (
            "{}/./leaf", "{}/a/../leaf", "/{}/a//leaf/", "{}/a/../../leaf", "{}/leaf")
        return rng.choice(choices).format(token)
    if family == 9:
        limit = 10 ** 12 if ood else 100
        values = [rng.randrange(-limit, limit) for _ in range(rng.randrange(2, 9))]
        if ood:
            values += [values[0]] * rng.randrange(3, 8)
        return tuple(values)
    raise ValueError("Unknown family")


def payload_id(family: int, payload: Any) -> str:
    """Canonical input identity, independent of split and serial number."""
    return json.dumps([family, payload], ensure_ascii=False, separators=(",", ":"))


class Suite:
    def __init__(self, seed: int, skills: Tuple[str, ...], initial: Tuple[int, ...],
                 implementations: Tuple[Tuple[Callable, ...], ...],
                 cases_by_split: Dict[str, Tuple[Case, ...]]):
        self.seed = seed
        self.skills = skills
        self.initial = initial
        self.variants = tuple(tuple("v{}".format(i) for i in range(len(group))) for group in implementations)
        self._implementations = implementations
        self._cases_by_split = cases_by_split

    def cases(self, split: str) -> List[Case]:
        if split not in self._cases_by_split:
            raise ValueError("Unknown split: {!r}".format(split))
        return list(self._cases_by_split[split])

    def evaluate(self, library: Tuple[int, ...], cases: Sequence[Case],
                 disabled: Optional[int] = None) -> List[int]:
        if len(library) != len(self.skills):
            raise ValueError("A library must select one variant for every skill")
        if any(not isinstance(v, int) or v < 0 or v >= len(self.variants[i]) for i, v in enumerate(library)):
            raise ValueError("Invalid variant index")
        if disabled is not None and (not isinstance(disabled, int) or not 0 <= disabled < len(self.skills)):
            raise ValueError("Invalid disabled skill")
        result = []
        for case in cases:
            function = _FALLBACKS[case.family] if case.family == disabled else self._implementations[case.family][library[case.family]]
            try:
                actual = function(case.payload)
                result.append(int(actual == case.expected))
            except Exception:
                result.append(0)
        return result


def build_suite(seed: int, n_per_family: int = 80) -> Suite:
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not isinstance(n_per_family, int) or n_per_family < 1:
        raise ValueError("n_per_family must be a positive integer")
    permutation_rng = random.Random("editbench-variants-v1:{}".format(seed))
    implementations = []
    for candidates in _CANDIDATES:
        shuffled = list(candidates)
        permutation_rng.shuffle(shuffled)
        implementations.append(tuple(shuffled))
    initial_rng = random.Random("editbench-initial-v1:{}".format(seed))
    initial = tuple(initial_rng.randrange(len(group)) for group in implementations)
    cases_by_split, seen = {}, set()
    for split in SPLITS:
        cases = []
        for family in range(len(SKILLS)):
            rng = random.Random("editbench-data-v1:{}:{}:{}".format(seed, split, family))
            count, attempts = 0, 0
            while count < n_per_family:
                attempts += 1
                if attempts > n_per_family * 1000:
                    raise RuntimeError("Unable to generate enough distinct inputs")
                payload = _payload(family, rng, split == "test_ood")
                identity = payload_id(family, payload)
                if identity in seen:
                    continue
                seen.add(identity)
                expected = REFERENCES[family](payload)
                case_id = "{}:{}:{}:{}".format(seed, split, family, count)
                cases.append(Case(case_id, family, payload, expected))
                count += 1
        cases_by_split[split] = tuple(cases)
    return Suite(seed, SKILLS, initial, tuple(implementations), cases_by_split)
