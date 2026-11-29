"""Install-wizard orchestration for ``portopt setup`` (SPEC D4).

Two entry points share one persist+bootstrap core:
- ``run_setup_noninteractive`` — flags/env for CI; fails loud, never loops.
- ``run_setup_interactive`` — drives a `Prompter`.

Secrets are validated live and the database is brought up and migrated *before*
anything is written, so a failure at any of those steps leaves nothing persisted.
"""

from __future__ import annotations

import logging
import os

from app.setup import (
    config_file,
    docker_bootstrap,
    lifecycle,
    llm_backend,
    path_install,
    secret_store,
    terms,
    validators,
)
from app.setup.prompts import Prompter

# Stable prompt messages (also used as keys by NonInteractivePrompter in tests).
_MSG_PASSPHRASE = "Master passphrase:"  # noqa: S105 - UI label, not a secret
_MSG_PASSPHRASE_CONFIRM = "Confirm master passphrase:"  # noqa: S105 - UI label
_MSG_FRED_KEY = "FRED API key (optional — paste it, or press Enter to skip):"
_MSG_CONFIGURE_LLM = "Configure the fund LLM backend?"
_MSG_LLM_PROVIDER = (
    "Portfolio data you enter (holdings, constraints, optimisation inputs) is "
    "sent to the provider you choose.\nLLM provider:"
)
_MSG_LLM_MODEL = "LLM model id (type - to clear a stored one):"
_MSG_LLM_BASE_URL = (
    "LLM base URL (blank for the hosted default, type - to clear a stored one):"
)
_MSG_LLM_KEY = "LLM API key:"
_MSG_AWS_REGION = "AWS region:"
_MSG_AZURE_ENDPOINT = "Azure OpenAI endpoint:"
_MSG_AZURE_API_VERSION = "Azure OpenAI API version:"
_MSG_AZURE_DEPLOYMENT = "Azure OpenAI deployment name:"

# Sensible model default per provider (blank = the operator must type one).
_LLM_DEFAULT_MODEL = {"ollama": "deepseek-v4.1-flash:cloud"}
# Config keys that only make sense for the provider that wrote them. Staging a
# provider replaces all of them, because the config merge would otherwise carry a
# previous provider's endpoint/model onto the new one (and send its key there).
_LLM_PROVIDER_SCOPED_KEYS = (
    "llm_model",
    "llm_fallback_model",
    "llm_base_url",
    "aws_region",
    "azure_openai_endpoint",
    "azure_openai_api_version",
    "azure_openai_deployment_name",
)
# Interactive re-prompts for a rejected key before giving up (bounded so a
# NonInteractivePrompter can never spin forever).
_LLM_KEY_ATTEMPTS = 3
# Bounded for the same reason when choosing a new master passphrase.
_PASSPHRASE_ATTEMPTS = 3
# Typed at a prompt or passed as --llm-model/--llm-base-url, these remove the stored
# value. A blank cannot: the plain-stdin prompter turns it into the offered default and
# a blank flag means "not given", so a stored local URL could never be unset.
_CLEAR_SENTINELS = frozenset({"-", "none"})


class SetupError(RuntimeError):
    """Raised when the wizard cannot complete (validation or config error)."""


def _is_first_run() -> bool:
    """True when neither the secret store nor the config file exists yet.

    Gates the one-time auto-launch: a first interactive setup brings the stack up,
    but a re-run never does (the plan's ``interactive + TTY + not --no-launch``, once).
    """
    return not (
        secret_store.DEFAULT_SECRETS_PATH.exists()
        or config_file.DEFAULT_CONFIG_PATH.exists()
    )


def _require_acceptable_passphrase(passphrase: str) -> None:
    """Reject a passphrase too short to protect a newly created secret store."""
    if len(passphrase) < secret_store.MIN_PASSPHRASE_LENGTH:
        raise SetupError(
            "The master passphrase must be at least "
            f"{secret_store.MIN_PASSPHRASE_LENGTH} characters."
        )


def _prompt_new_passphrase(prompter: Prompter) -> str:
    """Prompt for a passphrase to create a store with, and make the user confirm it.

    A typo here would lock the user out of the store with no recovery path, so the
    passphrase is entered twice; a too-short or mismatched entry re-prompts.
    """
    for _ in range(_PASSPHRASE_ATTEMPTS):
        pw = prompter.password(_MSG_PASSPHRASE)
        if not pw:
            raise SetupError("A master passphrase is required.")
        try:
            _require_acceptable_passphrase(pw)
        except SetupError as exc:
            prompter.error(str(exc))
            continue
        if prompter.password(_MSG_PASSPHRASE_CONFIRM) == pw:
            return pw
        prompter.error("The passphrases do not match; try again.")
    raise SetupError(
        f"No acceptable master passphrase after {_PASSPHRASE_ATTEMPTS} attempts."
    )


def _resolve_interactive_passphrase(prompter: Prompter, supplied: str | None) -> str:
    """Pick the master passphrase from arg, env or prompt.

    Creating a store enforces the minimum length (and a confirmation when prompted);
    an existing store is only ever opened with its original passphrase, so that one
    is not policed — decrypting it is the check.
    """
    pw = supplied or os.getenv("PORTOPT_PASSPHRASE")
    creating = not secret_store.store_exists()
    if pw:
        if creating:
            _require_acceptable_passphrase(pw)
        return pw
    if creating:
        return _prompt_new_passphrase(prompter)
    pw = prompter.password(_MSG_PASSPHRASE)
    if not pw:
        raise SetupError("A master passphrase is required.")
    return pw


def _merge_with_existing_secrets(
    new: dict[str, str], passphrase: str
) -> dict[str, str]:
    """Merge ``new`` over the already-stored secrets so a re-run never wipes them.

    A missing store (first run) starts empty. A store that will not decrypt with the
    given passphrase fails loud — overwriting it would silently destroy the user's
    secrets (the Immich anti-pattern the spec forbids).
    """
    try:
        existing = secret_store.load_secrets(passphrase)
    except secret_store.SecretStoreNotFoundError:
        existing = {}
    except secret_store.InvalidPassphraseError as exc:
        raise SetupError(
            "The existing secret store could not be decrypted with this passphrase; "
            "re-run with the original passphrase. If it is lost, delete "
            f"{secret_store.DEFAULT_SECRETS_PATH} and run setup again "
            "(every stored key must then be re-entered)."
        ) from exc
    return {**existing, **new}


def _preflight() -> None:
    """Verify Docker and the checkout before anything is persisted.

    A stopped local runtime is booted first, as ``portopt start`` does, so setup works
    from a cold machine. No checkout means no compose file to bring the db up from;
    finding that out after the secret store and config were written leaves a half-done
    install whose re-run is no longer a first run, so it would never auto-launch.
    """
    docker_bootstrap.ensure_docker()
    docker_bootstrap.compose_dir()


def _persist_and_bootstrap(
    secrets: dict[str, str],
    config: dict[str, object],
    passphrase: str,
    *,
    skip_path_install: bool = False,
) -> None:
    # Decrypt-check first and bootstrap before writing: a failure at either step must
    # leave no store/config behind, or the retry stops counting as a first run (no
    # auto-launch) and is pinned to the first attempt's passphrase.
    merged = _merge_with_existing_secrets(secrets, passphrase)
    docker_bootstrap.bring_up_db()
    docker_bootstrap.migrate()
    secret_store.save_secrets(merged, passphrase)
    # Merge, never clobber: a re-run that omits a section must keep the config the
    # earlier run persisted (and the repo_path recorded below).
    config_file.update_config(config)
    # Recorded even when the PATH step is skipped (`--skip-path-install`, and so
    # `--non-interactive`): it is a config write, and the `optimizer` command typed in
    # a new terminal finds the checkout only through it.
    _record_checkout()
    if not skip_path_install:
        _prepare_path()


def _record_checkout() -> None:
    """Record the checkout so the ``optimizer`` command finds it from any directory.

    Best-effort: secrets are already encrypted and the DB migrated, so a failure here
    is a warning and never fails the whole setup.
    """
    try:
        # Only a real checkout is recorded: the fallback ``resolve_repo`` returns for a
        # tool install with no clone points into site-packages and would mislead the
        # `optimizer` command on PATH into using it.
        repo = path_install.locate_repo()
        if repo is not None:
            path_install.persist_repo_path(repo)
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Could not record the checkout for the `optimizer` command on PATH: %s.",
            exc,
        )


def _prepare_path() -> None:
    """Drop an old launcher and keep the bin directory on PATH.

    Best-effort and in that order: secrets are already encrypted and the DB migrated,
    so no failure here may fail the whole setup. Each step is guarded on its own so a
    leftover that cannot be deleted does not also skip the PATH edit; the user gets a
    warning naming the manual fix. ``optimizer`` itself is installed by uv with the
    tool, so nothing is installed here. These two steps change the user's
    ``~/.local/bin`` and PATH, which is why a skipped PATH step leaves them alone.
    """
    logger = logging.getLogger(__name__)
    _remove_old_launcher()
    try:
        path_install.ensure_bin_dir_on_path()
    except path_install.PathInstallError as exc:
        logger.warning(
            "Could not add the tool's bin directory to PATH: %s. "
            "Add it to PATH manually.",
            exc,
        )


def _remove_old_launcher() -> None:
    """Remove the launcher an older setup linked into ``~/.local/bin``, and log it.

    A failure is a warning: the stale link would shadow the tool's own ``optimizer``,
    but secrets are already stored and the database migrated, so setup carries on.
    """
    logger = logging.getLogger(__name__)
    try:
        removed = path_install.remove_legacy_launcher()
    except OSError as exc:
        logger.warning(
            "Could not remove the old `optimizer` launcher from ~/.local/bin: %s. "
            "Delete it by hand so the new `optimizer` command on PATH is used.",
            exc,
        )
        return
    if removed:
        logger.info(
            "Removed the old optimizer launcher: %s",
            ", ".join(str(path) for path in removed),
        )


def _auto_launch(passphrase: str) -> None:
    """Bring the stack up after a first setup; a failure is a warning, not a rollback.

    Setup has already persisted secrets and migrated, so a launch failure (Docker
    down, image build error) must not undo it — the operator can retry with
    ``portopt start``.
    """
    try:
        lifecycle.run_start(passphrase)
    except Exception as exc:
        # Deliberately broad: setup is already persisted + migrated, so no launch
        # error (Docker down, build failure, bad passphrase) may undo it.
        logging.getLogger(__name__).warning(
            "Could not auto-launch the stack: %s. Run `portopt start` to bring it up.",
            exc,
        )


def _clean_secret(value: str | None) -> str:
    """Strip the whitespace a paste or a CRLF env file leaves around a credential.

    A stray space or newline is an illegal HTTP header value, which surfaces as a
    network failure rather than a rejected key.
    """
    return (value or "").strip()


def _llm_key_env(provider: str) -> str:
    """The env var a provider's key may also arrive in (upper-cased secret name)."""
    return llm_backend.PROVIDER_SECRET_NAMES[provider].upper()


def _typed_value(answer: str) -> str:
    """A prompt answer stripped; a clear sentinel becomes blank (= unset)."""
    value = answer.strip()
    return "" if value.lower() in _CLEAR_SENTINELS else value


def _carry_forward(given: str | None, stored: object) -> str | None:
    """The value a model/base-URL flag resolves to.

    The flag wins; a blank or absent flag keeps ``stored``; a clear sentinel drops it.
    """
    if not (given or "").strip():
        return str(stored) if stored else None
    return _typed_value(given or "") or None


def _stage_llm(
    config: dict[str, object],
    secrets: dict[str, str],
    *,
    provider: str,
    model: str | None,
    base_url: str | None,
    fields: dict[str, str | None],
    secret_name: str | None,
    key: str | None,
    existing: dict[str, object],
) -> None:
    """Stage validated LLM choices: non-secret → ``config``, key → ``secrets``.

    A provider switch replaces the whole provider-scoped section: anything not
    supplied here is staged as ``None`` so ``config_file.update_config`` deletes the
    value the previous provider left. A re-run of the same provider keeps the keys the
    wizard never asks about (``llm_fallback_model``); ``model`` and ``base_url`` are
    the resolved answers, so ``None`` there clears the stored value.
    """
    if existing.get("llm_provider") != provider:
        config.update(dict.fromkeys(_LLM_PROVIDER_SCOPED_KEYS))
    config["llm_provider"] = provider
    config["llm_model"] = model or None
    config["llm_base_url"] = base_url or None
    if provider == "aws" and fields.get("region"):
        config["aws_region"] = fields["region"]
    if provider == "microsoft":
        for cfg_key, field_key in (
            ("azure_openai_endpoint", "endpoint"),
            ("azure_openai_api_version", "api_version"),
            ("azure_openai_deployment_name", "deployment_name"),
        ):
            if fields.get(field_key):
                config[cfg_key] = fields[field_key]
    if secret_name and key:
        secrets[secret_name] = key


def _configure_llm_noninteractive(
    config: dict[str, object],
    secrets: dict[str, str],
    *,
    llm_provider: str | None,
    llm_model: str | None,
    llm_base_url: str | None,
    llm_key: str | None,
    skip_validation: bool = False,
) -> None:
    """Stage the fund LLM backend from flags/env; validate before anything persists.

    ``llm_provider`` unset → no LLM config (fund keeps its env-free default). Re-running
    the stored provider keeps a model/base URL the flags do not mention, and the key is
    validated against that same effective base URL, so what is probed is what is stored.
    """
    if not llm_provider:
        return
    if llm_provider not in validators.SUPPORTED_LLM_PROVIDERS:
        raise SetupError(
            f"Unknown LLM provider {llm_provider!r}; expected one of "
            f"{', '.join(validators.SUPPORTED_LLM_PROVIDERS)}."
        )
    existing = config_file.load_config()
    stored = existing if existing.get("llm_provider") == llm_provider else {}
    llm_model = _carry_forward(llm_model, stored.get("llm_model"))
    llm_base_url = _carry_forward(llm_base_url, stored.get("llm_base_url"))
    fields = _llm_fields_from_env(llm_provider, llm_base_url)
    secret_name = llm_backend.PROVIDER_SECRET_NAMES.get(llm_provider)
    key: str | None = None
    if secret_name and llm_backend.needs_key(llm_provider, llm_base_url):
        key = _clean_secret(llm_key) or _clean_secret(
            os.getenv(_llm_key_env(llm_provider))
        )
        if not key:
            raise SetupError(
                f"{llm_provider} needs an API key "
                f"(--llm-key or {_llm_key_env(llm_provider)})."
            )
    if not validators.validate_llm(
        llm_provider,
        key=key,
        base_url=llm_base_url,
        skip_validation=skip_validation,
        **fields,
    ):
        raise SetupError(f"{llm_provider} credentials failed validation.")
    _stage_llm(
        config,
        secrets,
        provider=llm_provider,
        model=llm_model,
        base_url=llm_base_url,
        fields=fields,
        secret_name=secret_name,
        key=key,
        existing=existing,
    )


def _llm_fields_from_env(provider: str, base_url: str | None) -> dict[str, str | None]:
    """Provider-specific non-secret fields, sourced from env in non-interactive runs."""
    if provider == "aws":
        return {"region": os.getenv("AWS_REGION") or base_url}
    if provider == "microsoft":
        return {
            "endpoint": os.getenv("AZURE_OPENAI_ENDPOINT") or base_url,
            "api_version": os.getenv("OPENAI_API_VERSION"),
            "deployment_name": os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        }
    return {}


def _prompt_required(prompter: Prompter, message: str) -> str:
    """Prompt until the answer is non-blank (bounded, like the key retry).

    The validators reject a blank required field the same way as a bad key, so
    leaving it empty here would surface later as a misleading "key rejected" loop.

    Raises:
        SetupError: If the answer is still blank after ``_LLM_KEY_ATTEMPTS`` tries.
    """
    label = message.rstrip(":")
    for _ in range(_LLM_KEY_ATTEMPTS):
        answer = prompter.text(message).strip()
        if answer:
            return answer
        prompter.error(f"{label} is required.")
    raise SetupError(f"{label} is required.")


def _prompt_llm_fields(prompter: Prompter, provider: str) -> dict[str, str | None]:
    """Prompt provider-specific required fields (env auto-detected first)."""
    if provider == "aws":
        return {
            "region": os.getenv("AWS_REGION")
            or _prompt_required(prompter, _MSG_AWS_REGION)
        }
    if provider == "microsoft":
        return {
            "endpoint": os.getenv("AZURE_OPENAI_ENDPOINT")
            or _prompt_required(prompter, _MSG_AZURE_ENDPOINT),
            "api_version": os.getenv("OPENAI_API_VERSION")
            or _prompt_required(prompter, _MSG_AZURE_API_VERSION),
            "deployment_name": os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
            or _prompt_required(prompter, _MSG_AZURE_DEPLOYMENT),
        }
    return {}


def _validate_llm_key_with_retry(
    prompter: Prompter,
    provider: str,
    base_url: str | None,
    fields: dict[str, str | None],
    *,
    skip_validation: bool = False,
) -> str:
    """Prompt for the key and validate; re-prompt on rejection (network → abort)."""
    env_key = _clean_secret(os.getenv(_llm_key_env(provider)))
    for _ in range(_LLM_KEY_ATTEMPTS):
        key = env_key or _clean_secret(prompter.password(_MSG_LLM_KEY))
        if validators.validate_llm(
            provider,
            key=key,
            base_url=base_url,
            skip_validation=skip_validation,
            **fields,
        ):
            return key
        env_key = ""  # discard a bad env key so the next round prompts
        prompter.error("That LLM key was rejected; try again.")
    raise SetupError(
        f"{provider} key failed validation after {_LLM_KEY_ATTEMPTS} attempts."
    )


def _configure_llm_interactive(
    prompter: Prompter,
    config: dict[str, object],
    secrets: dict[str, str],
    *,
    existing: dict[str, object] | None = None,
    reconfigure: bool = False,
    skip_validation: bool = False,
) -> None:
    """Prompt for the fund LLM backend, validate before persist.

    Declining keeps fund.config's env-free default (or, on a re-run, the provider the
    earlier run persisted — the merge preserves it). The "configure?" prompt defaults
    to reconfigure: off on a first run / a reuse re-run, on when ``--reconfigure`` asks
    to change it. Model and base-URL defaults are pre-filled from ``existing`` config
    only when it was written for the same provider; blank or a clear sentinel (``-``)
    removes the stored value. A rejected key re-prompts; an unreachable service raises
    ``ValidationNetworkError``.
    """
    existing = existing or {}
    if not prompter.confirm(_MSG_CONFIGURE_LLM, default=reconfigure):
        return
    provider = prompter.select(_MSG_LLM_PROVIDER, validators.SUPPORTED_LLM_PROVIDERS)
    # A stored model/URL belongs to the provider that wrote it. Offering it for
    # another provider would make a bare Enter probe the new key against the old host.
    same = existing if existing.get("llm_provider") == provider else {}
    model = _typed_value(
        prompter.text(
            _MSG_LLM_MODEL,
            default=str(
                same.get("llm_model") or _LLM_DEFAULT_MODEL.get(provider) or ""
            ),
        )
    )
    base_url = (
        _typed_value(
            prompter.text(
                _MSG_LLM_BASE_URL, default=str(same.get("llm_base_url") or "")
            )
        )
        or None
    )
    fields = _prompt_llm_fields(prompter, provider)

    secret_name = llm_backend.PROVIDER_SECRET_NAMES.get(provider)
    key: str | None = None
    if secret_name and llm_backend.needs_key(provider, base_url):
        key = _validate_llm_key_with_retry(
            prompter, provider, base_url, fields, skip_validation=skip_validation
        )
    elif not validators.validate_llm(
        provider, base_url=base_url, skip_validation=skip_validation, **fields
    ):
        raise SetupError(f"{provider} configuration failed validation.")

    _stage_llm(
        config,
        secrets,
        provider=provider,
        model=model or None,
        base_url=base_url,
        fields=fields,
        secret_name=secret_name,
        key=key,
        existing=existing,
    )


def run_setup_noninteractive(
    *,
    passphrase: str | None,
    fred_key: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_key: str | None = None,
    skip_path_install: bool = False,
    skip_validation: bool = False,
    reconfigure: bool = False,
    accept_yahoo_terms: bool = False,
) -> None:
    """Non-interactive setup from flags/env — fails loud, persists nothing on error.

    A re-run merges the given flags over the existing store/config (never wiping an
    untouched secret); ``skip_validation`` bypasses the live credential checks; CI
    never auto-launches (that is an interactive-only, first-run step). Yahoo's terms
    must be accepted with ``accept_yahoo_terms`` unless an earlier setup stored the
    acknowledgement; otherwise ``terms.YahooTermsNotAcceptedError`` is raised before
    Docker is touched.
    """
    if not passphrase:
        raise SetupError(secret_store.MASTER_PHRASE_REQUIRED_MESSAGE)
    if not secret_store.store_exists():
        _require_acceptable_passphrase(passphrase)
    config = terms.acknowledge(
        None, config_file.load_config(), accepted_flag=accept_yahoo_terms
    )
    _preflight()

    secrets: dict[str, str] = {}
    fred_key = _clean_secret(fred_key)

    if fred_key:
        if not skip_validation and not validators.validate_fred(fred_key):
            raise SetupError("FRED API key failed validation.")
        secrets["fred_api_key"] = fred_key

    _configure_llm_noninteractive(
        config,
        secrets,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_key=llm_key,
        skip_validation=skip_validation,
    )

    _persist_and_bootstrap(
        secrets, config, passphrase, skip_path_install=skip_path_install
    )


def run_setup_interactive(
    prompter: Prompter,
    *,
    passphrase: str | None = None,
    skip_path_install: bool = False,
    skip_validation: bool = False,
    reconfigure: bool = False,
    no_launch: bool = False,
    accept_yahoo_terms: bool = False,
) -> None:
    """Interactive setup via the prompt seam; each credential validates before persist.

    A first run (no store/config) brings the stack up at the end unless ``no_launch``;
    a re-run never auto-launches and merges over the existing store/config, pre-filling
    the LLM prompts from what was persisted. ``skip_validation`` bypasses live checks.
    Yahoo's terms are asked first, unless ``accept_yahoo_terms`` is set or an earlier
    setup stored the acknowledgement; declining raises
    ``terms.YahooTermsNotAcceptedError`` before Docker or any other prompt.
    """
    existing = config_file.load_config()
    config = terms.acknowledge(prompter, existing, accepted_flag=accept_yahoo_terms)
    _preflight()
    first_run = _is_first_run()

    pw = _resolve_interactive_passphrase(prompter, passphrase)

    secrets: dict[str, str] = {}

    # Optional integrations: ask for the key directly, empty answer = skip. A y/N
    # gate here was paste-hostile — a key pasted at the confirm prompt jams it.
    # Rule 2: auto-detect exported env vars before prompting.
    fred_key = (os.getenv("FRED_API_KEY") or prompter.password(_MSG_FRED_KEY)).strip()
    if fred_key:
        if not skip_validation and not validators.validate_fred(fred_key):
            raise SetupError("FRED API key failed validation.")
        secrets["fred_api_key"] = fred_key

    _configure_llm_interactive(
        prompter,
        config,
        secrets,
        existing=existing,
        reconfigure=reconfigure,
        skip_validation=skip_validation,
    )

    _persist_and_bootstrap(secrets, config, pw, skip_path_install=skip_path_install)

    if first_run and not no_launch:
        _auto_launch(pw)
