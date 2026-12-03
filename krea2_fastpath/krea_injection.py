"""Serialize installations on a shared Comfy backing and unwind their actual owners."""
from functools import partial
from threading import Lock, RLock
from weakref import WeakKeyDictionary, ref

from comfy.patcher_extension import CallbacksMP, PatcherInjection, WrappersMP


KEY = "krea2_fastpath.lifecycle"
_backings = WeakKeyDictionary()
_registry_lock = Lock()


class _Backing:
    def __init__(self):
        self.lock = RLock()
        self.owners = []

    def live(self):
        self.owners[:] = [owner for owner in self.owners if owner() is not None]
        return self.owners[-1]() if self.owners else None


def _backing(model):
    with _registry_lock:
        state = _backings.get(model)
        if state is None:
            state = _backings[model] = _Backing()
        return state


def defer(patcher, restore):
    patcher._krea_restorations.append(restore)


def _uninstall(patcher):
    # Keep cleaning up independent frames even if a foreign ejector fails.
    errors = []
    def call(fn):
        try:
            fn(patcher)
        except BaseException as exc:
            errors.append(exc)

    patcher._krea_restorations = []
    for injection in reversed(patcher._krea_completed):
        call(injection.eject)
    patcher._krea_completed = []
    patcher.is_injected = False
    for callback in patcher.get_all_callbacks(CallbacksMP.ON_EJECT_MODEL):
        call(callback)
    for restore in patcher._krea_restorations:
        call(restore)
    patcher._krea_restorations.clear()
    if errors:
        raise errors[0]


def _install(patcher):
    patcher._krea_completed = []
    try:
        for group in patcher.injections.values():
            for injection in group:
                injection.inject(patcher)
                patcher._krea_completed.append(injection)
                patcher.is_injected = True
        if patcher.is_injected:
            for callback in patcher.get_all_callbacks(CallbacksMP.ON_INJECT_MODEL):
                callback(patcher)
            for injection in patcher._krea_completed:
                if isinstance(injection, ForwardInjection):
                    injection.finish(patcher)
    except BaseException as failure:
        try:
            _uninstall(patcher)
        except BaseException as cleanup_failure:
            raise failure from cleanup_failure
        raise


class ForwardInjection(PatcherInjection):
    def __init__(self, run):
        super().__init__(run.inject, run.schedule_eject)
        self.finish = run.finish_install


def _inject(patcher):
    state = _backing(patcher.model)
    with state.lock:
        current = state.live()
        if patcher.skip_injection or patcher.is_injected or (current is patcher and not patcher.injections):
            return
        resume = current is not None and current is not patcher and current.is_injected
        if resume:
            _uninstall(current)
        try:
            _install(patcher)
        except BaseException:
            if resume:
                _install(current)
            raise
        # An empty installation also owns its execution interval. Otherwise a
        # clean parent immediately inherits its suspended child's adapters.
        state.owners[:] = [owner for owner in state.owners if owner() is not patcher]
        state.owners.append(ref(patcher))


def _eject(patcher):
    state = _backing(patcher.model)
    with state.lock:
        current = state.live()
        state.owners[:] = [owner for owner in state.owners if owner() is not patcher]
        if current is patcher:
            try:
                if patcher.is_injected:
                    _uninstall(patcher)
            finally:
                previous = state.live()
                if previous is not None:
                    _install(previous)


def _sample(executor, *args, **kwargs):
    patcher = executor.class_obj.model_patcher
    state = _backing(patcher.model)
    with state.lock:
        return executor(*args, **kwargs)


_sample.preserves_krea_text = True


def _on_clone(parent, child):
    child.is_injected = False
    _bind(child)


def _call_live(fn, owner_ref):
    # Cyclic GC clears weak references before Comfy calls detach in __del__.
    owner = owner_ref()
    if owner is not None:
        fn(owner)


def _keep_lifecycle_on_patcher(patcher, hooks, target, model_options, registered):
    # Comfy just copied its patcher callbacks into the per-sample transformer
    # options. These three run on the patcher; their copies disable Krea's
    # text-fusion cache. Preserve every foreign callback in the sample.
    callbacks = (model_options or {}).get("transformer_options", {}).get("callbacks", {})
    if callbacks is patcher.callbacks:
        return
    for event, fn in _lifecycle_callbacks:
        groups = callbacks.get(event)
        if groups and KEY in groups:
            other = [callback for callback in groups[KEY] if callback is not fn]
            if other:
                groups[KEY] = other
            else:
                del groups[KEY]
            if not groups:
                del callbacks[event]


_lifecycle_callbacks = ((CallbacksMP.ON_CLONE, _on_clone), (CallbacksMP.ON_PRE_RUN, _inject),
                        (CallbacksMP.ON_REGISTER_ALL_HOOK_PATCHES, _keep_lifecycle_on_patcher))


def _bind(patcher):
    patcher.inject_model = partial(_call_live, _inject, ref(patcher))
    patcher.eject_model = partial(_call_live, _eject, ref(patcher))
    for event, fn in _lifecycle_callbacks:
        if fn not in patcher.get_callbacks(event, KEY):
            patcher.add_callback_with_key(event, KEY, fn)
    if not patcher.get_wrappers(WrappersMP.OUTER_SAMPLE, KEY):
        patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, KEY, _sample)


def manage(clone):
    state = _backing(clone.model)
    with state.lock:
        # A stock clone inherits the flag even though only its ancestor installed
        # these hooks. Adopt that installation before localizing its managers.
        parents = []
        source = clone.parent
        while source is not None and source.model is clone.model:
            parents.append(source)
            source = source.parent
        for parent in reversed(parents):
            if _on_clone in parent.get_callbacks(CallbacksMP.ON_CLONE, KEY):
                continue
            if parent.is_injected and state.live() is None:
                parent._krea_completed = [i for group in parent.injections.values() for i in group]
                state.owners.append(ref(parent))
            else:
                parent.is_injected = False
            _bind(parent)
        if _on_clone not in clone.get_callbacks(CallbacksMP.ON_CLONE, KEY):
            clone.is_injected = False
            _bind(clone)
