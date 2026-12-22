"""Direct unit tests for the shared decorator metadata helpers."""

from __future__ import annotations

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


def _trigger(**attrs):
    """Return a minimal trigger stand-in for metadata tests."""
    return SimpleNamespace(**attrs)


class TestCodeOrigin:
    """Tests for code_origin."""

    def test_returns_path_and_line_for_plain_function(self):
        def handler():
            pass

        origin = code_origin(handler)

        assert origin is not None
        path, line = origin.rsplit(":", 1)
        assert path == inspect.getsourcefile(handler)
        assert path.endswith("test_decorator_metadata.py")
        assert line == str(handler.__code__.co_firstlineno)

    def test_accepts_lambda(self):
        handler = lambda value: value  # noqa: E731

        origin = code_origin(handler)

        assert origin is not None
        path, line = origin.rsplit(":", 1)
        assert path.endswith("test_decorator_metadata.py")
        assert line == str(handler.__code__.co_firstlineno)

    def test_accepts_bound_method(self):
        class Handler:
            def run(self):
                pass

        method = Handler().run

        origin = code_origin(method)

        assert origin is not None
        assert origin.endswith(f":{Handler.run.__code__.co_firstlineno}")

    def test_unwraps_functools_wrapped_function(self):
        def inner():
            pass

        @functools.wraps(inner)
        def wrapper():
            return inner()

        origin = code_origin(wrapper)

        assert origin is not None
        path, line = origin.rsplit(":", 1)
        assert path == inspect.getsourcefile(inner)
        assert line == str(inner.__code__.co_firstlineno)
        assert (
            origin
            != f"{inspect.getsourcefile(wrapper)}:{wrapper.__code__.co_firstlineno}"
        )

    def test_returns_none_for_builtin_without_source(self):
        assert code_origin(len) is None

    def test_returns_none_for_callable_instance_without_code(self):
        class CallableHandler:
            def __call__(self):
                pass

        assert code_origin(CallableHandler()) is None

    def test_returns_none_for_function_without_source_file(self):
        namespace = {}
        exec("def compiled_handler():\n    pass\n", namespace)  # noqa: S102

        assert code_origin(namespace["compiled_handler"]) is None

    def test_returns_none_when_unwrap_fails(self):
        def looping_handler():
            pass

        looping_handler.__wrapped__ = looping_handler

        assert code_origin(looping_handler) is None


class TestStageTrigger:
    """Tests for stage_trigger."""

    def test_creates_pending_triggers_attribute(self):
        def handler():
            pass

        trigger = _trigger(name="first")

        result = stage_trigger(handler, trigger)

        assert result is None
        assert getattr(handler, PENDING_TRIGGERS_ATTR) == [trigger]

    def test_appends_across_repeated_calls(self):
        def handler():
            pass

        first, second, third = (
            _trigger(name="1"),
            _trigger(name="2"),
            _trigger(name="3"),
        )

        stage_trigger(handler, first)
        stage_trigger(handler, second)
        stage_trigger(handler, third)

        assert getattr(handler, PENDING_TRIGGERS_ATTR) == [first, second, third]

    def test_appends_to_existing_pending_list_in_place(self):
        def handler():
            pass

        initial = _trigger(name="existing")
        existing = [initial]
        setattr(handler, PENDING_TRIGGERS_ATTR, existing)
        new_trigger = _trigger(name="new")

        stage_trigger(handler, new_trigger)

        assert getattr(handler, PENDING_TRIGGERS_ATTR) is existing
        assert existing == [initial, new_trigger]

    def test_pending_triggers_are_isolated_per_function(self):
        def first_handler():
            pass

        def second_handler():
            pass

        first_trigger = _trigger(name="first")
        second_trigger = _trigger(name="second")

        stage_trigger(first_handler, first_trigger)
        stage_trigger(second_handler, second_trigger)

        assert getattr(first_handler, PENDING_TRIGGERS_ATTR) == [first_trigger]
        assert getattr(second_handler, PENDING_TRIGGERS_ATTR) == [second_trigger]


class TestSplitDirectRegistrationArg:
    """Tests for split_direct_registration_arg."""

    def test_function_is_direct_registration(self):
        def handler():
            pass

        fn, value = split_direct_registration_arg(handler)

        assert fn is handler
        assert value is None

    def test_lambda_is_direct_registration(self):
        handler = lambda: None  # noqa: E731

        fn, value = split_direct_registration_arg(handler)

        assert fn is handler
        assert value is None

    def test_bound_method_is_direct_registration(self):
        class Handler:
            def run(self):
                pass

        method = Handler().run

        fn, value = split_direct_registration_arg(method)

        assert fn is method
        assert value is None

    @pytest.mark.parametrize("value", ["/custom/path", "name", ""])
    def test_string_is_registration_option(self, value):
        assert split_direct_registration_arg(value) == (None, value)

    def test_list_is_registration_option(self):
        tags = ["entrypoint", "billing"]

        assert split_direct_registration_arg(tags) == (None, tags)

    def test_none_is_registration_option(self):
        assert split_direct_registration_arg(None) == (None, None)

    def test_other_values_are_registration_options(self):
        class CallableOption:
            def __call__(self):
                pass

        callable_option = CallableOption()
        for value in (0, {}, callable_option):
            fn, resolved = split_direct_registration_arg(value)
            assert fn is None
            assert resolved is value

    def test_class_is_not_direct_registration(self):
        class Handler:
            pass

        fn, value = split_direct_registration_arg(Handler)

        assert fn is None
        assert value is Handler


class TestResolveReasonerMetadataTriggers:
    """Trigger merging and code_origin stamping in resolve_reasoner_metadata."""

    def test_no_triggers_defaults_to_warn(self):
        def handler():
            pass

        triggers, accepts_webhook = resolve_reasoner_metadata(handler)

        assert triggers == []
        assert accepts_webhook == "warn"

    def test_returns_a_new_list_for_existing_triggers(self):
        existing = _trigger(name="existing")

        def handler():
            pass

        handler._reasoner_triggers = [existing]

        triggers, _ = resolve_reasoner_metadata(handler)

        assert triggers == [existing]
        assert triggers is not handler._reasoner_triggers
        assert handler._reasoner_triggers == [existing]

    def test_explicit_triggers_are_merged_and_upgrade_accepts_webhook(self):
        trigger = _trigger(source="stripe")

        def handler():
            pass

        triggers, accepts_webhook = resolve_reasoner_metadata(
            handler, triggers=[trigger]
        )

        assert triggers == [trigger]
        assert accepts_webhook is True

    def test_existing_explicit_and_staged_triggers_merge_in_order(self):
        existing = _trigger(name="existing")
        explicit = _trigger(name="explicit")
        staged_a = _trigger(name="staged-a")
        staged_b = _trigger(name="staged-b")

        def handler():
            pass

        handler._reasoner_triggers = [existing]
        stage_trigger(handler, staged_a)
        stage_trigger(handler, staged_b)

        triggers, accepts_webhook = resolve_reasoner_metadata(
            handler, triggers=[explicit]
        )

        assert triggers == [existing, explicit, staged_a, staged_b]
        assert accepts_webhook is True
        assert not hasattr(handler, PENDING_TRIGGERS_ATTR)

    def test_staged_triggers_alone_are_merged_and_attribute_removed(self):
        staged = _trigger(name="staged")

        def handler():
            pass

        stage_trigger(handler, staged)

        triggers, accepts_webhook = resolve_reasoner_metadata(handler)

        assert triggers == [staged]
        assert accepts_webhook is True
        assert not hasattr(handler, PENDING_TRIGGERS_ATTR)

    def test_empty_pending_list_does_not_add_triggers(self):
        def handler():
            pass

        setattr(handler, PENDING_TRIGGERS_ATTR, [])

        triggers, accepts_webhook = resolve_reasoner_metadata(handler)

        assert triggers == []
        assert accepts_webhook == "warn"

    def test_triggers_none_is_treated_as_no_triggers(self):
        def handler():
            pass

        triggers, accepts_webhook = resolve_reasoner_metadata(handler, triggers=None)

        assert triggers == []
        assert accepts_webhook == "warn"

    def test_triggers_without_source_origin_are_left_untouched(self):
        trigger = _trigger(name="no-origin")

        triggers, accepts_webhook = resolve_reasoner_metadata(len, triggers=[trigger])

        assert triggers == [trigger]
        assert not hasattr(trigger, "code_origin")
        assert accepts_webhook is True


class TestResolveReasonerMetadataCodeOrigin:
    """code_origin stamping in resolve_reasoner_metadata."""

    def test_stamps_code_origin_on_explicit_triggers(self):
        trigger = _trigger(source="stripe")

        def handler():
            pass

        triggers, _ = resolve_reasoner_metadata(handler, triggers=[trigger])

        assert triggers == [trigger]
        assert trigger.code_origin == code_origin(handler)
        assert trigger.code_origin is not None
        assert trigger.code_origin.endswith(f":{handler.__code__.co_firstlineno}")

    def test_stamps_code_origin_on_staged_triggers(self):
        trigger = _trigger(source="stripe")

        def handler():
            pass

        stage_trigger(handler, trigger)

        triggers, _ = resolve_reasoner_metadata(handler)

        assert triggers == [trigger]
        assert trigger.code_origin == code_origin(handler)

    def test_preserves_preexisting_code_origin(self):
        custom_origin = "custom/path.py:999"
        preserved = _trigger(name="preserved", code_origin=custom_origin)
        missing = _trigger(name="missing")
        empty = _trigger(name="empty", code_origin="")

        def handler():
            pass

        triggers, _ = resolve_reasoner_metadata(
            handler, triggers=[preserved, missing, empty]
        )

        assert triggers == [preserved, missing, empty]
        assert preserved.code_origin == custom_origin
        assert missing.code_origin == code_origin(handler)
        assert empty.code_origin == code_origin(handler)

    def test_preserves_code_origin_on_existing_triggers(self):
        existing = _trigger(name="existing", code_origin="existing.py:10")

        def handler():
            pass

        handler._reasoner_triggers = [existing]

        triggers, _ = resolve_reasoner_metadata(handler)

        assert triggers == [existing]
        assert existing.code_origin == "existing.py:10"

    def test_no_source_origin_leaves_preexisting_origin_unchanged(self):
        existing = _trigger(name="existing", code_origin="existing.py:10")
        missing = _trigger(name="missing")

        triggers, _ = resolve_reasoner_metadata(len, triggers=[existing, missing])

        assert triggers == [existing, missing]
        assert existing.code_origin == "existing.py:10"
        assert not hasattr(missing, "code_origin")


class TestResolveReasonerMetadataAcceptsWebhook:
    """accepts_webhook resolution in resolve_reasoner_metadata."""

    @pytest.mark.parametrize("explicit", [True, False, "warn"])
    def test_explicit_value_wins_over_triggers_and_existing(self, explicit):
        trigger = _trigger(source="stripe")

        def handler():
            pass

        handler._accepts_webhook = False
        stage_trigger(handler, _trigger(source="staged"))

        _, accepts_webhook = resolve_reasoner_metadata(
            handler, triggers=[trigger], accepts_webhook=explicit
        )

        assert accepts_webhook == explicit

    def test_existing_warn_upgraded_when_explicit_triggers_added(self):
        def handler():
            pass

        handler._accepts_webhook = "warn"

        _, accepts_webhook = resolve_reasoner_metadata(
            handler, triggers=[_trigger(source="stripe")]
        )

        assert accepts_webhook is True

    def test_existing_warn_upgraded_when_staged_triggers_added(self):
        def handler():
            pass

        handler._accepts_webhook = "warn"
        stage_trigger(handler, _trigger(source="schedule"))

        _, accepts_webhook = resolve_reasoner_metadata(handler)

        assert accepts_webhook is True

    def test_existing_warn_without_triggers_is_kept(self):
        def handler():
            pass

        handler._accepts_webhook = "warn"

        _, accepts_webhook = resolve_reasoner_metadata(handler)

        assert accepts_webhook == "warn"

    def test_existing_warn_not_upgraded_by_empty_trigger_list(self):
        def handler():
            pass

        handler._accepts_webhook = "warn"

        _, accepts_webhook = resolve_reasoner_metadata(handler, triggers=[])

        assert accepts_webhook == "warn"

    @pytest.mark.parametrize("existing", [True, False, "warn"])
    def test_existing_value_is_kept_without_new_triggers(self, existing):
        def handler():
            pass

        handler._accepts_webhook = existing

        _, accepts_webhook = resolve_reasoner_metadata(handler)

        assert accepts_webhook == existing

    def test_existing_false_is_kept_even_with_triggers(self):
        def handler():
            pass

        handler._accepts_webhook = False

        _, accepts_webhook = resolve_reasoner_metadata(
            handler, triggers=[_trigger(source="stripe")]
        )

        assert accepts_webhook is False

    def test_existing_true_is_kept_with_triggers(self):
        def handler():
            pass

        handler._accepts_webhook = True

        _, accepts_webhook = resolve_reasoner_metadata(
            handler, triggers=[_trigger(source="stripe")]
        )

        assert accepts_webhook is True

    def test_existing_triggers_only_without_accepts_default_to_true(self):
        def handler():
            pass

        handler._reasoner_triggers = [_trigger(source="stripe")]

        _, accepts_webhook = resolve_reasoner_metadata(handler)

        assert accepts_webhook is True

    def test_existing_triggers_keep_explicit_false(self):
        def handler():
            pass

        handler._reasoner_triggers = [_trigger(source="stripe")]
        handler._accepts_webhook = False

        _, accepts_webhook = resolve_reasoner_metadata(handler)

        assert accepts_webhook is False

    def test_pending_delete_failure_is_ignored(self):
        staged = _trigger(name="staged")

        class PendingOnRead:
            def __getattr__(self, name):
                if name == PENDING_TRIGGERS_ATTR:
                    return [staged]
                raise AttributeError(name)

            def __delattr__(self, name):
                raise AttributeError(name)

        handler = PendingOnRead()

        triggers, accepts_webhook = resolve_reasoner_metadata(handler)

        assert triggers == [staged]
        assert accepts_webhook is True
