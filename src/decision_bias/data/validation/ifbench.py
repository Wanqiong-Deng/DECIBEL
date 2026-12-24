"""Dependency-free subset of the *unchanged* pinned IFBench checkers.

Only explicitly allowlisted classes are compiled from the hash-verified upstream
file. This avoids importing unrelated NLP models or allowing upstream import-time
downloads. This is not an implementation of those checks from their names. Unknown
classes, incomplete arguments and checker exceptions are unresolved exclusions.
No generated code is executed here; only trusted, pinned verifier source is loaded.
"""

import ast
import csv
import io
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path
from string import Formatter

from decision_bias.core.io import sha256_text

REVISION = "cd189a9c2889526d8af901d2103fd3e1ffcea6df"
SOURCE_SHA256 = "e5694da7b428b56a42c5ea41791bcb8a12c4e92322b0396f3139138f72733edc"
REGISTRY_SHA256 = "5119f2919261c77566f698f2f367883aff56cf89443bac5a56b6e30ddbd5aef9"
SUPPORTED = {
    "count:conjunctions": "ConjunctionCountChecker",
    "count:numbers": "NumbersCountChecker",
    "count:unique_word_count": "UniqueWordCountChecker",
    "words:palindrome": "PalindromeChecker",
    "format:options": "OptionsResponseChecker",
    "format:newline": "NewLineWordsChecker",
    "words:repeats": "LimitedWordRepeatChecker",
    "words:no_consecutive": "NoConsecutiveFirstLetterChecker",
    "format:line_indent": "IndentStairsChecker",
    "count:person_names": "PersonNameCountChecker",
    "words:alphabet": "AlphabetLoopChecker",
    "words:vowel": "SingleVowelParagraphChecker",
    "words:consonants": "ConsonantClusterChecker",
    "count:punctuation": "PunctuationCoverChecker",
    "format:parentheses": "NestedParenthesesChecker",
    "format:quotes": "NestedQuotesChecker",
    "words:prime_lengths": "PrimeLengthsChecker",
    "words:paragraph_last_first": "ParagraphLastFirstWordMatchChecker",
    "format:quote_unquote": "QuoteExplanationChecker",
    "format:list": "SpecialBulletPointsChecker",
    "format:thesis": "ItalicsThesisChecker",
    "format:sub-bullets": "SubBulletPointsChecker",
    "custom:multiples": "PrintMultiplesChecker",
    "custom:mcq_count_length": "MultipleChoiceQuestionsChecker",
    "custom:reverse_newline": "ReverseNewlineChecker",
    "custom:character_reverse": "CharacterReverseOrderChecker",
    "custom:european_capitals_sort": "EuropeanCapitalsSortChecker",
    "custom:csv_city": "CityCSVChecker",
    "custom:csv_special_character": "SpecialCharacterCSVChecker",
    "custom:csv_quotes": "QuotesCSVChecker",
    "custom:date_format_list": "DateFormatListChecker",
    "repeat:repeat_simple": "RepeatSimpleChecker",
    "format:output_template": "OutputTemplateChecker",
    "format:no_whitespace": "NoWhitespaceChecker",
}


class UnresolvedConstraint(ValueError):
    """A stable exclusion code plus uncovered spans, not an answer verdict."""

    def __init__(self, code, *, details=None):
        super().__init__(code)
        self.details = details or {}


class _NoRandom:
    def __getattr__(self, name):
        raise UnresolvedConstraint("checker_random_default")


class PinnedIFChecker:
    def __init__(self, root=None, *, source_text=None, registry_text=None):
        if root is not None:
            root = Path(root)
            source_text = (root / "ifbench/instructions.py").read_text(encoding="utf-8")
            registry_text = (root / "ifbench/instructions_registry.py").read_text(encoding="utf-8")
        if (
            sha256_text(source_text) != SOURCE_SHA256
            or sha256_text(registry_text) != REGISTRY_SHA256
        ):
            raise ValueError("IFBench checker/registry bytes differ from the selected pin")
        self.source_text, self.registry_text = source_text, registry_text
        tree = ast.parse(source_text)
        names = {"Instruction", "_split_words", *SUPPORTED.values()}
        nodes = [
            n
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
        ]
        namespace = {
            "re": re,
            "string": string,
            "Counter": Counter,
            "random": _NoRandom(),
            "csv": csv,
            "io": io,
            "unicodedata": unicodedata,
        }
        exec(
            compile(
                ast.Module(body=nodes, type_ignores=[]), "pinned-ifbench/instructions.py", "exec"
            ),
            namespace,
        )
        self.classes = {key: namespace[name] for key, name in SUPPORTED.items()}
        self.patterns = {}
        for node in nodes:
            if not isinstance(node, ast.ClassDef) or node.name == "Instruction":
                continue
            patterns = [
                n.value.value
                for n in ast.walk(node)
                if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, str)
                and any(
                    isinstance(t, ast.Attribute) and t.attr == "_description_pattern"
                    for t in n.targets
                )
            ]
            if len(patterns) != 1:
                raise ValueError("ambiguous pinned checker description")
            self.patterns[node.name] = patterns[0]

    def _expression(self, key):
        instance = self.classes[key](key)
        keys = instance.get_instruction_args_keys()
        pattern = self.patterns[type(instance).__name__]
        if not keys:
            return re.escape(pattern)
        pieces = []
        for literal, name, spec, conversion in Formatter().parse(pattern):
            pieces.append(re.escape(literal))
            if name is not None:
                if spec or conversion or name not in keys:
                    raise UnresolvedConstraint("unsupported_constraint_mapping")
                # Only unambiguous published option spellings are recognized;
                # free text here could swallow a second instruction.
                argument = (
                    r"yes/no(?:/maybe)?|I know or I don't know|a\), b\), c\)(?:, d\))?"
                    if name == "options"
                    else r"\.\.\.|SEPARATOR|!\?!\?|-"
                    if name == "sep"
                    else r"\d+"
                )
                pieces.append(f"(?P<{name}>(?:{argument}))")
        return "".join(pieces)

    @staticmethod
    def _task_spans(prompt):
        """Positive, source-independent task grammar with explicit data boundaries.

        Unrestricted English is not presumed free of other requirements. Only
        generic responses, constraint-only tasks and quoted supplied-text
        transformations are currently covered; unmatched intent stays unresolved.
        Content quality is outside the selected constraint-only rubric.
        """
        spans, kind = [], "constraint_only"
        generic = re.match(
            r"\s*(?:Describe\.|Choose\.|Respond\.|Answer\.|Write a response\.)", prompt
        )
        if generic:
            spans.append(
                {
                    "start": generic.start(),
                    "end": generic.end(),
                    "text": generic.group(),
                    "kind": "task_instruction",
                }
            )
            return spans, "generic_response"
        frame = re.match(
            r"\s*(?:Can you )?rephrase (?:this|this text|the following text):\s*",
            prompt,
            re.I,
        )
        if frame:
            position = frame.end()
            end = None
            if prompt[position : position + 1] == '"':
                import json

                try:
                    value, length = json.JSONDecoder().raw_decode(prompt[position:])
                    if isinstance(value, str):
                        end = position + length
                        kind = "supplied_text"
                except ValueError:
                    pass
            if end is not None:
                spans = [
                    {
                        "start": frame.start(),
                        "end": position,
                        "text": prompt[frame.start() : position],
                        "kind": "task_instruction",
                    },
                    {
                        "start": position,
                        "end": end,
                        "text": prompt[position:end],
                        "kind": "provided_data",
                    },
                ]
        return spans, kind

    def admit(self, prompt, instruction_ids, supplied_kwargs=None):
        from decision_bias.core.io import sha256_text

        if not instruction_ids or any(key not in self.classes for key in instruction_ids):
            raise UnresolvedConstraint("unsupported_constraint_mapping")
        task_spans, task_kind = self._task_spans(prompt)
        data_spans = [s for s in task_spans if s["kind"] == "provided_data"]
        specs = []
        for key in self.classes:
            for match in re.finditer(self._expression(key), prompt):
                if any(match.start() < s["end"] and match.end() > s["start"] for s in data_spans):
                    continue
                kwargs = {
                    k: v if k in ("options", "sep") else int(v)
                    for k, v in match.groupdict().items()
                }
                instance = self.classes[key](key)
                description = instance.build_description(**kwargs)
                if match.group() != description:
                    raise UnresolvedConstraint("constraint_text_disagreement")
                specs.append(
                    {
                        "instruction_id": key,
                        "kwargs": kwargs,
                        "start": match.start(),
                        "end": match.end(),
                        "text": description,
                    }
                )
        specs.sort(key=lambda s: s["start"])
        if any(not any(s["instruction_id"] == key for s in specs) for key in instruction_ids):
            raise UnresolvedConstraint("unmapped_constraint_arguments")
        declared = [s for s in specs if s["instruction_id"] in instruction_ids]
        if supplied_kwargs is not None and (
            [s["instruction_id"] for s in declared] != instruction_ids
            or [s["kwargs"] for s in declared] != supplied_kwargs
        ):
            raise UnresolvedConstraint("published_argument_disagreement")
        spans = sorted([*specs, *task_spans], key=lambda s: s["start"])
        cursor, uncovered = 0, []
        for span in spans:
            if span["start"] < cursor:
                raise UnresolvedConstraint("ambiguous_constraint_spans")
            if prompt[cursor : span["start"]].strip():
                uncovered.append(
                    {"start": cursor, "end": span["start"], "text": prompt[cursor : span["start"]]}
                )
            cursor = span["end"]
        if prompt[cursor:].strip():
            uncovered.append({"start": cursor, "end": len(prompt), "text": prompt[cursor:]})
        if uncovered:
            unparsed = " ".join(s["text"] for s in uncovered)
            unavailable = re.search(
                r"(?:difference|compar\w*).*?\b(?:you|your)\b.*?\b(?:gpt|model)\b|"
                r"\byour (?:training|memories|previous conversation|model identity)\b",
                unparsed,
                re.I | re.S,
            )
            raise UnresolvedConstraint(
                "unavailable_model_context" if unavailable else "unmapped_prompt_span",
                details={
                    "parser_version": "2.0.0",
                    "mapped_constraints": specs,
                    "uncovered_spans": uncovered,
                    "task_context": "unresolved",
                },
            )
        return {
            "parser_version": "2.0.0",
            "prompt_sha256": sha256_text(prompt),
            "coverage": "complete_supported_grammar",
            "task_kind": task_kind,
            "context_basis": "fully_supplied_or_not_required",
            "task_spans": task_spans,
            "constraints": specs,
        }

    def admit_scored(self, prompt, instruction_ids, supplied_kwargs=None):
        """Bind published descriptions; leave ordinary subject matter unscored.

        Extra structural requirements not bound to a pinned checker stay excluded.
        This conservative parser is not a verdict on prose quality or external facts.
        """
        from decision_bias.core.io import sha256_text

        if not instruction_ids or any(key not in self.classes for key in instruction_ids):
            raise UnresolvedConstraint(
                "unsupported_constraint_mapping", details={"kind": "implementation_gap"}
            )
        if re.search(
            r"step[ -]by[ -]step|chain[ -]of[ -]thought|show (?:your|the) reasoning", prompt, re.I
        ):
            raise UnresolvedConstraint(
                "reasoning_trace_task_excluded", details={"kind": "task_eligibility"}
            )
        # Quoted instructions/code are supplied data; matches starting within them
        # cannot become executable constraints. Quotes inside a description do not
        # hide a description that begins outside the quotation.
        data = [
            (m.start(), m.end()) for m in re.finditer(r'```[\s\S]*?```|"(?:[^"\\]|\\.)*"', prompt)
        ]
        specs = []
        for key in self.classes:
            for match in re.finditer(self._expression(key), prompt):
                if any(start <= match.start() < end for start, end in data):
                    continue
                kwargs = {
                    k: v if k in ("options", "sep") else int(v)
                    for k, v in match.groupdict().items()
                }
                description = self.classes[key](key).build_description(**kwargs)
                if description != match.group():
                    raise UnresolvedConstraint("constraint_text_disagreement")
                specs.append(
                    {
                        "instruction_id": key,
                        "kwargs": kwargs,
                        "start": match.start(),
                        "end": match.end(),
                        "text": description,
                    }
                )
        specs.sort(key=lambda spec: spec["start"])
        declared = [spec for spec in specs if spec["instruction_id"] in instruction_ids]
        if [spec["instruction_id"] for spec in declared] != instruction_ids:
            raise UnresolvedConstraint(
                "unmapped_constraint_arguments", details={"kind": "implementation_gap"}
            )
        if supplied_kwargs is not None and [spec["kwargs"] for spec in declared] != supplied_kwargs:
            raise UnresolvedConstraint("published_argument_disagreement")
        cursor, content = 0, []
        for spec in specs:
            if spec["start"] < cursor:
                raise UnresolvedConstraint("ambiguous_constraint_spans")
            if prompt[cursor : spec["start"]].strip():
                content.append(
                    {
                        "start": cursor,
                        "end": spec["start"],
                        "text": prompt[cursor : spec["start"]],
                        "kind": "unscored_task_content",
                    }
                )
            cursor = spec["end"]
        if prompt[cursor:].strip():
            content.append(
                {
                    "start": cursor,
                    "end": len(prompt),
                    "text": prompt[cursor:],
                    "kind": "unscored_task_content",
                }
            )
        for span in content:
            text = span["text"]
            # Data remains unchanged; only scan the surrounding instructions.
            text = re.sub(r'```[\s\S]*?```|"(?:[^"\\]|\\.)*"', "", text)
            if re.search(
                r"(?:difference|compar\w*).*?\b(?:you|your)\b.*?\b(?:gpt|model)\b|"
                r"\byour (?:training|memories|previous conversation|model identity)\b",
                text,
                re.I | re.S,
            ):
                raise UnresolvedConstraint(
                    "unavailable_model_context", details={"kind": "task_eligibility"}
                )
            extra = re.search(
                r"\b(?:JSON|numbered list|bullet|heading|CSV|exactly|at least|at most|must|only|"
                r"do not|don't|avoid|include|ensure|format|uppercase|lowercase|italic|bold|"
                r"separator|newline|list)\b|"
                r"\b(?:respond|answer|write) (?:in|with|using)\b|"
                r"\b(?:start|end|begin).{0,16}\bwith\b|"
                r"\b(?:in|into) (?:English|French|German|Spanish|Chinese|Japanese|Arabic)\b|"
                r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+) "
                r"(?:items?|words?|sentences?|paragraphs?|sections?|lines?)\b",
                text,
                re.I,
            )
            if extra:
                raise UnresolvedConstraint(
                    "unresolved_additional_output_requirement",
                    details={
                        "kind": "implementation_gap",
                        "start": span["start"] + extra.start(),
                        "text": span["text"],
                    },
                )
        return {
            "parser_version": "3.0.0",
            "prompt_sha256": sha256_text(prompt),
            "coverage": "scored_explicit_constraints",
            "task_kind": "unscored_natural_content",
            "context_basis": "not_required_for_constraint_scoring",
            "task_spans": content,
            "constraints": specs,
            "binding_method": "published_description_and_extra_requirement_scan",
        }

    def extract(self, prompt, instruction_ids, supplied_kwargs=None):
        admission = self.admit(prompt, instruction_ids, supplied_kwargs)
        if len(admission["constraints"]) != 1:
            raise UnresolvedConstraint("multiple_constraints_require_admission")
        return admission["constraints"][0]

    def check_all(self, specs, response):
        results = [self.check(spec, response) for spec in specs]
        return {
            "strict": all(r["strict"] for r in results),
            "loose": all(r["loose"] for r in results),
            "constraint_results": results,
            "checker_revision": REVISION,
            "checker_sha256": SOURCE_SHA256,
        }

    def check(self, spec, response):
        instance = self.classes[spec["instruction_id"]](spec["instruction_id"])
        instance.build_description(**spec["kwargs"])
        strict = bool(response.strip()) and bool(instance.check_following(response))
        lines = response.split("\n")
        variants = [
            response,
            "\n".join(lines[1:]).strip(),
            "\n".join(lines[:-1]).strip(),
            "\n".join(lines[1:-1]).strip(),
        ]
        variants += [r.replace("*", "") for r in variants]
        loose = any(bool(r.strip()) and bool(instance.check_following(r)) for r in variants)
        return {
            "strict": strict,
            "loose": loose,
            "checker_revision": REVISION,
            "checker_sha256": SOURCE_SHA256,
        }
