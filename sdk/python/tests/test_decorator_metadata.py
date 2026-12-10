"""Direct unit tests for agentfield.decorator_metadata."""

import functools
import inspect
from types import SimpleNamespace

import pytest

from agentfield.decorator_metadata import (
    PENDING_TRIGGERS_ATTR,
    code_origin,
    resolve_reasoner_metadata,
    split_direct_registration_arg,
    stage_trigger,
)


def _make_func():
    def handler(payload):
        return payload

    return handler


def _trigger(**kwargs):
    return SimpleNamespace(code_origin=None, **kwargs)


class TestCodeOrigin:
    def test_returns_path_and_line_for_plain_function(self):
        fn = _make_func()

        origin = code_origin(fn)

        expected = f"{inspect.getsourcefile(fn)}:{fn.__code__.co_firstlineno}"
        assert origin == expected

    def test_unwraps_decorated_function(self):
        inner = _make_func()

        @functools.wraps(inner)
        def wrapper(*args, **kwargs):
            return inner(*args, **kwargs)

        assert code_origin(wrapper) == code_origin(inner)

    def test_returns_none_for_builtin_without_source(self):
        assert code_origin(len) is None


class TestSplitDirectRegistrationArg:
    def test_function_is_direct_registration(self):
        fn = _make_func()

        assert split_direct_registration_arg(fn) == (fn, None)

    def test_bound_method_is_direct_registration(self):
        class Holder:
            def method(self):
                return None

        method = Holder().method

        assert split_direct_registration_arg(method) == (method, None)

    @pytest.mark.parametrize("value", ["my_reasoner", ["tag-a", "tag-b"], None])
    def test_non_callable_values_are_options(self, value):
        assert split_direct_registration_arg(value) == (None, value)


class TestStageTrigger:
    def test_creates_pending_list_on_first_call(self):
        fn = _make_func()
        trigger = _trigger()

        stage_trigger(fn, trigger)

        assert getattr(fn, PENDING_TRIGGERS_ATTR) == [trigger]

    def test_appends_across_repeated_calls(self):
        fn = _make_func()
        first, second = _trigger(), _trigger()

        stage_trigger(fn, first)
        stage_trigger(fn, second)

        assert getattr(fn, PENDING_TRIGGERS_ATTR) == [first, second]


class TestResolveReasonerMetadataTriggers:
    def test_merges_existing_explicit_and_staged_triggers_in_order(self):
        fn = _make_func()
        existing, explicit, staged = _trigger(), _trigger(), _trigger()
        fn._reasoner_triggers = [existing]
        stage_trigger(fn, staged)

        merged, _ = resolve_reasoner_metadata(fn, triggers=[explicit])

        assert merged == [existing, explicit, staged]

    def test_removes_pending_triggers_attribute(self):
        fn = _make_func()
        stage_trigger(fn, _trigger())

        resolve_reasoner_metadata(fn)

        assert not hasattr(fn, PENDING_TRIGGERS_ATTR)

    def test_stamps_code_origin_on_triggers_without_one(self):
        fn = _make_func()
        trigger = _trigger()

        merged, _ = resolve_reasoner_metadata(fn, triggers=[trigger])

        assert merged[0].code_origin == code_origin(fn)

    def test_preserves_existing_code_origin(self):
        fn = _make_func()
        trigger = SimpleNamespace(code_origin="elsewhere.py:7")

        resolve_reasoner_metadata(fn, triggers=[trigger])

        assert trigger.code_origin == "elsewhere.py:7"

    def test_no_triggers_returns_empty_list(self):
        merged, _ = resolve_reasoner_metadata(_make_func())

        assert merged == []


class TestResolveReasonerMetadataAcceptsWebhook:
    @pytest.mark.parametrize("explicit", [True, False, "warn"])
    def test_explicit_value_always_wins(self, explicit):
        fn = _make_func()
        fn._accepts_webhook = "warn"
        stage_trigger(fn, _trigger())

        _, accepts = resolve_reasoner_metadata(
            fn, triggers=[_trigger()], accepts_webhook=explicit
        )

        assert accepts == explicit

    def test_warn_is_upgraded_when_explicit_triggers_added(self):
        fn = _make_func()
        fn._accepts_webhook = "warn"

        _, accepts = resolve_reasoner_metadata(fn, triggers=[_trigger()])

        assert accepts is True

    def test_warn_is_upgraded_when_staged_triggers_added(self):
        fn = _make_func()
        fn._accepts_webhook = "warn"
        stage_trigger(fn, _trigger())

        _, accepts = resolve_reasoner_metadata(fn)

        assert accepts is True

    @pytest.mark.parametrize("existing", [True, False])
    def test_existing_value_is_kept(self, existing):
        fn = _make_func()
        fn._accepts_webhook = existing

        _, accepts = resolve_reasoner_metadata(fn, triggers=[_trigger()])

        assert accepts is existing

    def test_existing_warn_is_kept_when_only_previous_triggers_exist(self):
        fn = _make_func()
        fn._accepts_webhook = "warn"
        fn._reasoner_triggers = [_trigger()]

        _, accepts = resolve_reasoner_metadata(fn)

        assert accepts == "warn"

    def test_triggers_without_existing_value_give_true(self):
        _, accepts = resolve_reasoner_metadata(_make_func(), triggers=[_trigger()])

        assert accepts is True

    def test_nothing_set_gives_warn(self):
        _, accepts = resolve_reasoner_metadata(_make_func())

        assert accepts == "warn"
