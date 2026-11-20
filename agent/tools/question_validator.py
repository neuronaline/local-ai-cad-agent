"""Validate user answers against question schemas."""

from __future__ import annotations

import json
import math
import re
from typing import Any


class QuestionValidator:
    """Validates user answers for multi-question, single-question, and legacy formats."""

    @staticmethod
    def validate(question: dict[str, object], answer: str) -> bool:
        """Dispatch to the correct validator based on the question format."""
        questions = question.get("questions")
        if isinstance(questions, list) and questions:
            try:
                answers = json.loads(answer)
            except json.JSONDecodeError:
                # Not JSON — fall through to single/legacy validation.
                pass
            else:
                if isinstance(answers, dict):
                    if len(questions) == 1 and isinstance(questions[0], dict):
                        qid = str(questions[0].get("id", ""))
                        if qid and qid not in answers:
                            if "answer" in answers:
                                answers = {qid: answers["answer"]}
                            elif len(answers) == 1:
                                answers = {qid: next(iter(answers.values()))}
                    return QuestionValidator._validate_multi(questions, answers)
            # JSON parse failed or not a dict — try single-question format with raw text answer.
            if len(questions) == 1 and isinstance(questions[0], dict):
                return QuestionValidator._validate_single(questions[0], answer)
            return False
        if "question" in question:
            single_answer = answer
            try:
                parsed = json.loads(answer)
                if isinstance(parsed, dict):
                    if "answer" in parsed:
                        single_answer = parsed["answer"]
                    elif len(parsed) == 1:
                        single_answer = next(iter(parsed.values()))
            except json.JSONDecodeError:
                pass
            return QuestionValidator._validate_single(question, single_answer)
        return False

    @staticmethod
    def _matches_option(value: str, options: list[object]) -> bool:
        """Accept a trimmed, case-insensitive match against the option strings."""
        wanted = value.strip().casefold()
        return any(str(o).strip().casefold() == wanted for o in options)

    @staticmethod
    def _validate_multi(questions: list[dict[str, object]], answers: dict[str, object]) -> bool:
        """Validate a JSON dict of answers against a multi-question schema."""
        for q in questions:
            if not isinstance(q, dict):
                return False
            qid = q.get("id")
            if not isinstance(qid, str):
                return False
            required = q.get("required", True)
            input_type = q.get("input_type", "text")
            value = answers.get(qid, "")

            if input_type == "multiselect":
                options = q.get("options", [])
                if not isinstance(options, list):
                    return False
                if isinstance(value, list):
                    selected = [str(v).strip() for v in value if str(v).strip()]
                elif isinstance(value, str):
                    selected = [v.strip() for v in value.split(",") if v.strip()]
                else:
                    selected = []
                if not selected:
                    if required:
                        return False
                    continue
                if not all(QuestionValidator._matches_option(v, options) for v in selected):
                    return False
                continue

            # JSON numbers are valid number/select answers; ``bool`` is an ``int``
            # subclass but never a legitimate numeric answer.
            if (
                input_type in ("number", "select")
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                value = str(value)

            if not isinstance(value, str):
                if required:
                    return False
                continue
            if not value.strip():
                if required:
                    return False
                continue

            if input_type == "select":
                options = q.get("options", [])
                if not isinstance(options, list):
                    return False
                if not QuestionValidator._matches_option(value, options):
                    return False
            elif input_type == "number":
                if not QuestionValidator._is_valid_number_with_unit(value):
                    return False
        return True

    @staticmethod
    def _validate_single(question: dict[str, object], answer: Any) -> bool:
        """Validate an answer against a single question's schema."""
        input_type = question.get("input_type", "text")
        if (
            input_type in ("number", "select")
            and isinstance(answer, (int, float))
            and not isinstance(answer, bool)
        ):
            answer = str(answer)
        if input_type == "select":
            options = question.get("options", [])
            if not isinstance(options, list):
                return False
            return isinstance(answer, str) and QuestionValidator._matches_option(answer, options)
        if input_type == "multiselect":
            options = question.get("options", [])
            if not isinstance(options, list):
                return False
            if isinstance(answer, list):
                selected = [str(v).strip() for v in answer if str(v).strip()]
            elif isinstance(answer, str):
                try:
                    parsed = json.loads(answer)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    selected = [str(v).strip() for v in parsed if str(v).strip()]
                else:
                    selected = [value.strip() for value in answer.split(",") if value.strip()]
            else:
                return False
            return bool(selected) and all(
                QuestionValidator._matches_option(v, options) for v in selected
            )
        if not isinstance(answer, str):
            return False
        if input_type == "number":
            return QuestionValidator._is_valid_number_with_unit(answer)
        return bool(answer.strip())

    # Optional "%" prefix (e.g. "%20"), one dot/comma decimal number, optional unit suffix.
    _NUMBER_UNIT_RE = re.compile(
        r"^\s*(?:%\s*)?([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*([^\d\s]+)?\s*$"
    )
    _VALID_UNITS = frozenset(
        {
            "mm", "cm", "m", "in", "inch", "inches", '"',
            "deg", "degree", "degrees", "°", "derece", "rad",
            "%", "adet", "pcs", "x", "g", "kg", "ml", "l",
        }
    )

    @classmethod
    def _is_valid_number_with_unit(cls, value: str) -> bool:
        """Accept a finite number (dot or comma decimal) with optional common unit."""
        if not isinstance(value, str):
            return False
        match = cls._NUMBER_UNIT_RE.match(value)
        if not match:
            return False
        try:
            number = float(match.group(1).replace(",", "."))
        except ValueError:
            return False
        if not math.isfinite(number):
            return False
        unit = match.group(2)
        if unit:
            return unit.casefold() in cls._VALID_UNITS
        return True
