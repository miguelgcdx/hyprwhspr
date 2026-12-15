"""
REST API transcription backend.

Posts recorded audio as WAV to a user-configured HTTP endpoint (any
OpenAI-compatible transcription API) and returns the transcript.
Configuration is re-read on every request. The only state kept between
takes is a keep-alive connection pool, so warm takes skip TCP and TLS setup.
"""

import json
import queue
import re
import threading
import time
from typing import Optional

try:
    from ..service_log import log
except ImportError:
    from service_log import log

try:
    from ..dependencies import require_package
except ImportError:
    from dependencies import require_package

np = require_package('numpy')

try:
    from ..credential_manager import get_credential
except ImportError:
    from credential_manager import get_credential

try:
    from ..backend_utils import endpoint_key, is_valid_http_url, redact_url
except ImportError:
    from backend_utils import endpoint_key, is_valid_http_url, redact_url

try:
    from ..provider_registry import get_provider
except ImportError:
    from provider_registry import get_provider

try:
    from ..audio_resampler import resample_audio
except ImportError:
    from audio_resampler import resample_audio

# Speech-to-text APIs work at 16 kHz; uploading the mic's native rate (often
# 44.1/48 kHz) nearly triples the request body without improving transcripts.
UPLOAD_SAMPLE_RATE = 16000

# Hedge delay, from 50 ElevenLabs scribe takes on a lossy link: replies took
# 0.8-2.4 s up to 34 s of audio and 3.6 s for 62 s, while network stalls took
# 6-19 s. max(2.5, 1.5 + 0.05 x seconds) clears every normal reply (62 s -> 4.6 s)
# and fires early enough that a stalled take still lands in about 4 s.
HEDGE_MIN_DELAY = 2.5
HEDGE_BASE_DELAY = 1.5
HEDGE_DELAY_PER_AUDIO_SECOND = 0.05


def hedge_delay_for(audio_seconds):
    """Seconds to wait for a response before sending the hedged duplicate."""
    return max(HEDGE_MIN_DELAY, HEDGE_BASE_DELAY + HEDGE_DELAY_PER_AUDIO_SECOND * audio_seconds)


# Scribe v3 sometimes gets stuck emitting one word for most of a take (seen
# 2026-12-15: "Delegate" ~400 times in 40 s of speech that never said it). Real
# dictation does not repeat a phrase of up to four words six times in a row.
LOOP_MIN_REPEATS = 6
LOOP_MAX_PHRASE_WORDS = 4
LOOP_RETRY_TEMPERATURE = 0.4


def _loop_key(word):
    return re.sub(r'\W+', '', word.lower()) or word


def collapse_repetition_loops(text):
    """Return (text, runs): each phrase repeated LOOP_MIN_REPEATS+ times in a row kept once.

    Text without a loop is returned unchanged, whitespace included.
    """
    words = (text or '').split()
    keys = [_loop_key(word) for word in words]
    kept, runs, i = [], 0, 0
    while i < len(words):
        loop = _loop_at(keys, i)
        if loop:
            size, repeats = loop
            kept.extend(words[i:i + size])
            i += size * repeats
            runs += 1
        else:
            kept.append(words[i])
            i += 1
    return (' '.join(kept), runs) if runs else (text, 0)


def _loop_at(keys, start):
    """(phrase size, repeats) of the shortest phrase looping from ``start``, else None."""
    for size in range(1, LOOP_MAX_PHRASE_WORDS + 1):
        phrase = keys[start:start + size]
        if len(phrase) < size:
            return None
        repeats = 1
        while keys[start + repeats * size:start + (repeats + 1) * size] == phrase:
            repeats += 1
        if repeats >= LOOP_MIN_REPEATS:
            return size, repeats
    return None

from .base import TranscriptionBackend

_URL_RE = re.compile(r'[A-Za-z][A-Za-z0-9+.-]*://[^\s\'"<>()]+')
# urllib3 names the request target alone: "... with url: /path?query".
_URL_TARGET_RE = re.compile(r'(url: /[^\s?#\'"]*)[?#][^\s\'"]*')


def _safe_error(exc):
    """Exception type and message with URLs redacted for the log."""
    text = _URL_RE.sub(lambda match: redact_url(match.group(0)), str(exc))
    text = _URL_TARGET_RE.sub(r'\1', text)
    return f'{type(exc).__name__}: {text}' if text else type(exc).__name__


# Match transport frames only on failure. Looking at the innermost known
# operation distinguishes an implicit connect inside send() from an upload.
_TRANSPORT_PHASES = {
    ('socket', 'getaddrinfo'): 'dns',
    ('urllib3.util.connection', 'create_connection'): 'connect',
    ('ssl', 'do_handshake'): 'tls',
    ('http.client', 'send'): 'send-request',
    # urllib3 can suppress a send-side EPIPE/ECONNRESET and then try to
    # read a reply. A header-read error alone cannot confirm a full upload.
    ('http.client', 'getresponse'): 'send-or-wait-response-headers',
    ('requests.models', 'generate'): 'read-response-body',
}


def _post_with_diagnostics(session, url, request, label):
    started = time.monotonic()
    try:
        return session.post(url, **request)
    except Exception as failure:
        phase = 'unknown'
        errors = []
        seen = set()
        error = failure
        while error is not None and id(error) not in seen:
            seen.add(id(error))
            errors.append(type(error).__name__)
            trace = error.__traceback__
            while trace:
                frame = trace.tb_frame
                operation = (frame.f_globals.get('__name__'), frame.f_code.co_name)
                phase = _TRANSPORT_PHASES.get(operation, phase)
                trace = trace.tb_next
            error = error.__cause__ or error.__context__
        # Log types only: exception messages may contain URLs and credentials.
        log(f'[REST] POST failed attempt={label} phase={phase} elapsed={time.monotonic() - started:.3f}s '
            f'errors={" <- ".join(errors)}')
        raise


# Seconds a pooled keep-alive connection may sit idle before it is replaced.
POOL_IDLE_LIMIT = 45


class _Connection:
    """A requests session and whether it has already served a request.

    Only a warm session can hand out a pooled connection the server has
    since closed, so only a warm session earns the stale-connection retry.
    """

    def __init__(self, session):
        self.session = session
        self.warm = False
        self.idle_since = None

    def close(self):
        try:
            self.session.close()
        except Exception:
            pass


class _Attempt:
    """One in-flight POST of a hedged pair, run on its own thread and session.

    The thread reports its outcome on the shared queue unless the take has
    already been decided, in which case it closes its response and session.
    """

    def __init__(self, label, connection):
        self.label = label
        self.connection = connection
        self.started = time.monotonic()
        self.response = None
        self.error = None
        self.done = False
        self.abandoned = False
        self.lock = threading.Lock()

    @property
    def succeeded(self):
        return self.response is not None and self.response.status_code == 200

    def discard(self):
        """Release a losing attempt: now if it finished, else when it does."""
        with self.lock:
            if not self.done:
                self.abandoned = True
                return
        _close_response(self.response)
        self.connection.close()


def _close_response(response):
    if response is not None:
        try:
            response.close()
        except Exception:
            pass


class RestApiBackend(TranscriptionBackend):
    """Remote REST endpoint backend (no local model, no model lock)."""

    name = 'rest-api'
    is_local = False

    def __init__(self, manager):
        super().__init__(manager)
        self._requests = None
        # Keep-alive pool reused across takes. Only the thread running
        # transcribe() takes it out of or puts it back in this slot; a request
        # in flight owns its connection until the take is decided.
        self._pooled = None

    def _requests_client(self):
        """Load the REST-only dependency when this backend is actually used."""
        if self._requests is None:
            self._requests = require_package('requests')
        return self._requests

    def initialize(self) -> bool:
        """Configure REST API backend"""
        self._requests_client()

        # Attempt migration of API key if needed (backup in case config was loaded before migration)
        self.config.migrate_api_key_to_credential_manager()

        # Validate REST configuration
        endpoint_url = self.config.get_setting('rest_endpoint_url')

        if not endpoint_url:
            log('ERROR: REST backend selected but rest_endpoint_url not configured')
            return False

        if not is_valid_http_url(endpoint_url.strip() if isinstance(endpoint_url, str) else endpoint_url):
            log(f'WARNING: REST endpoint URL should be an http:// or https:// URL: {redact_url(endpoint_url)}')

        # Validate timeout is reasonable
        timeout = self.config.get_setting('rest_timeout', 30)
        if timeout < 1 or timeout > 300:
            log(f'WARNING: REST timeout should be between 1-300 seconds, got {timeout}')

        log(f'[BACKEND] Using REST API: {redact_url(endpoint_url)}')
        log(f'[REST] Timeout configured: {timeout}s')

        # Log user-defined config objects (sanitized)
        rest_headers = self.config.get_setting('rest_headers', {})
        rest_body = self.config.get_setting('rest_body', {})

        # Retrieve API key: prefer credential manager, fall back to config for backward compatibility
        api_key = None
        provider_id = self.config.get_setting('rest_api_provider')
        if provider_id:
            api_key = get_credential(provider_id)
            if api_key:
                log(f'[REST] API key configured (via credential manager, provider: {provider_id})')
            else:
                log(f'WARNING: [REST] Provider {provider_id} configured but API key not found in credential store')
        else:
            # Backward compatibility: check for old rest_api_key in config
            api_key = self.config.get_setting('rest_api_key')
            if api_key:
                log('[REST] API key configured (via rest_api_key - deprecated, consider migrating)')

        if rest_headers and isinstance(rest_headers, dict):
            header_count = len([k for k in rest_headers.keys() if rest_headers.get(k) is not None])
            if header_count > 0:
                log(f'[REST] Custom headers configured ({header_count} keys)')

        if rest_body and isinstance(rest_body, dict):
            body_count = len([k for k in rest_body.keys() if rest_body.get(k) is not None])
            if body_count > 0:
                log(f'[REST] Custom body fields configured ({body_count} fields)')

        fallbacks = self._resolve_endpoints(endpoint_url, warn=True)[1:]
        if fallbacks:
            log(f'[REST] Fallbacks: {", ".join(redact_url(url) for url in fallbacks)}')

        language = self.config.get_setting('language', None)
        if language:
            field = self._provider_language_field(provider_id)
            suffix = f' (as {field})' if field != 'language' else ''
            log(f'[REST] Language hint: {language}{suffix}')

        # Explicitly set to None to avoid confusion with top-level model setting
        self.current_model = None
        self.ready = True
        return True

    def _has_credential(self):
        """Whether requests carry a key: stored, legacy, or a custom auth header."""
        provider_id = self.config.get_setting('rest_api_provider')
        if provider_id:
            if get_credential(provider_id):
                return True
        elif self.config.get_setting('rest_api_key'):
            return True
        rest_headers = self.config.get_setting('rest_headers', {})
        auth_headers = self._auth_header_names(provider_id)
        return isinstance(rest_headers, dict) and any(
            str(key).lower() in auth_headers and value is not None
            for key, value in rest_headers.items())

    @classmethod
    def _auth_header_names(cls, provider_id):
        """Lowercased header names that carry a credential for this provider."""
        key_header = cls._provider_key_header(provider_id)
        return {'authorization', key_header.lower()} if key_header else {'authorization'}

    @staticmethod
    def _provider_key_header(provider_id):
        """Header a registered provider expects the bare key in, or None for Bearer auth."""
        if not provider_id:
            return None
        provider = get_provider(provider_id)
        return provider.get('api_key_header') if provider else None

    @staticmethod
    def _provider_request_format(provider_id):
        """Provider-specific multipart shape, or None for the OpenAI-style form."""
        provider = get_provider(provider_id) if provider_id else None
        return (provider or {}).get('request_format')

    @staticmethod
    def _assemblyai_dictation_parts(wav_bytes, body, language):
        """Multipart parts for AssemblyAI Dictation: the audio, and every option in one JSON config part."""
        config = dict(body)
        if language and 'language_codes' not in config:
            config['language_codes'] = [language]
        files = {'audio': ('audio.wav', wav_bytes, 'audio/wav')}
        if config:
            files['config'] = (None, json.dumps(config), 'application/json')
        return files, {}

    @staticmethod
    def _provider_language_field(provider_id):
        """Form field a registered provider reads the language from (ElevenLabs: language_code)."""
        provider = get_provider(provider_id) if provider_id else None
        return (provider or {}).get('language_field') or 'language'

    def _resolve_endpoints(self, endpoint_url, warn=False):
        """Primary first, then usable fallbacks, in order.

        Fallbacks are mirrors that get the primary's key, headers and body.
        Entries that are not HTTP(S) URLs with a host, or repeat an earlier
        endpoint, are dropped. So is an http:// fallback behind a keyed
        https:// primary: it would send the key in cleartext. Warnings name
        the index only, since the value may embed credentials.
        """
        primary = endpoint_url.strip() if isinstance(endpoint_url, str) else endpoint_url
        endpoints = [primary]
        fallbacks = self.config.get_setting('rest_fallback_endpoint_urls', [])
        if not isinstance(fallbacks, list):
            if warn:
                log('WARNING: rest_fallback_endpoint_urls must be an array; ignoring invalid value')
            return endpoints
        if not fallbacks:
            return endpoints

        seen = {endpoint_key(primary)} if is_valid_http_url(primary) else set()
        keyed_https = (isinstance(primary, str) and primary.lower().startswith('https://')
                       and self._has_credential())
        for index, url in enumerate(fallbacks):
            url = url.strip() if isinstance(url, str) else url
            if not is_valid_http_url(url):
                reason = 'invalid'
            elif endpoint_key(url) in seen:
                reason = 'duplicate'
            elif keyed_https and url.lower().startswith('http://'):
                reason = 'plain-http (would leak the key)'
            else:
                seen.add(endpoint_key(url))
                endpoints.append(url)
                continue
            if warn:
                log(f'WARNING: [REST] Ignoring {reason} rest_fallback_endpoint_urls entry at index {index}')
        return endpoints

    def _new_session(self):
        return self._requests_client().Session()

    def _checkout(self):
        """The pooled connection, or a fresh one; the caller owns it until _checkin.

        Home routers and NATs silently drop idle connections after a few
        minutes. Sending into such a socket stalls until the request timeout,
        so a pooled connection idle longer than POOL_IDLE_LIMIT is replaced;
        a fresh TLS handshake costs far less than a lost take.
        """
        connection, self._pooled = self._pooled, None
        if connection is not None and connection.idle_since is not None \
                and time.monotonic() - connection.idle_since > POOL_IDLE_LIMIT:
            connection.close()
            connection = None
        return connection or _Connection(self._new_session())

    def _checkin(self, connection):
        """Make ``connection`` the pool for the next take, closing any it replaces."""
        if self._pooled is not None and self._pooled is not connection:
            self._pooled.close()
        connection.idle_since = time.monotonic()
        self._pooled = connection

    def _post(self, connection, url, request, *, label, retry_stale=True):
        """POST once, retrying once on a fresh connection if a pooled one was stale.

        A server may close an idle keep-alive connection just as it is reused;
        that surfaces as a ConnectionError before any response. A connect
        timeout opened a new connection already, so it is not retried here.
        """
        requests = self._requests_client()
        try:
            response = _post_with_diagnostics(connection.session, url, request, label)
        except requests.exceptions.ConnectTimeout:
            raise
        except requests.exceptions.ConnectionError as exc:
            # requests wraps a timeout reading the response *body* as a
            # ConnectionError. This POST reached the server, even on a warm pool.
            if exc.args and isinstance(exc.args[0], requests.packages.urllib3.exceptions.ReadTimeoutError):
                raise requests.exceptions.ReadTimeout(str(exc)) from exc
            if not retry_stale or not connection.warm:
                raise
            log(f'WARNING: [REST] Pooled connection failed ({_safe_error(exc)}); '
                'retrying once on a fresh connection')
            connection.warm = False
            connection.close()
            response = _post_with_diagnostics(connection.session, url, request, f'{label}-stale-retry')
        connection.warm = True
        return response

    def _run_attempt(self, attempt, url, request, results, retry_stale):
        try:
            attempt.response = self._post(attempt.connection, url, request, label=attempt.label,
                                          retry_stale=retry_stale)
        except Exception as exc:
            attempt.error = exc
        with attempt.lock:
            attempt.done = True
            abandoned = attempt.abandoned
        if abandoned:
            _close_response(attempt.response)
            attempt.connection.close()
        else:
            results.put(attempt)

    def _start_attempt(self, label, connection, url, request, results, retry_stale):
        attempt = _Attempt(label, connection)
        threading.Thread(target=self._run_attempt, args=(attempt, url, request, results, retry_stale),
                         name=f'rest-{label}', daemon=True).start()
        return attempt

    def _send(self, url, request, hedge, *, label, retry_stale=True):
        """POST ``request`` to ``url``; return the response or raise like requests.post.

        ``hedge['delay']`` is the seconds to wait before sending one duplicate
        on a separate fresh connection, or None to send only one request. The
        first 200 response wins; if neither succeeds, the first request's
        outcome is used, as without hedging. The loser is discarded unread
        and the hedge budget is spent, so a take sends at most one duplicate.
        """
        delay = hedge.get('delay')
        timeout = request.get('timeout')
        if delay is None or (isinstance(timeout, (int, float)) and delay >= timeout):
            connection = self._checkout()
            try:
                return self._post(connection, url, request, label=label, retry_stale=retry_stale)
            finally:
                self._checkin(connection)

        results = queue.Queue()
        primary = self._start_attempt(label, self._checkout(), url, request, results, retry_stale)
        try:
            first = results.get(timeout=delay)
        except queue.Empty:
            first = None
        if first is not None:
            self._checkin(primary.connection)
            if first.error is not None:
                raise first.error
            return first.response

        hedge['delay'] = None
        elapsed = time.monotonic() - primary.started
        hedge_request = dict(request)
        if isinstance(timeout, (int, float)):
            # Keep the take inside the configured timeout, give or take one second.
            hedge_request['timeout'] = max(1.0, timeout - elapsed)
        log(f'[REST] Hedged request sent after {elapsed:.2f}s (no response yet)')
        duplicate = self._start_attempt('hedge' if label == 'primary' else f'{label}-hedge', _Connection(self._new_session()), url,
                                        hedge_request, results, retry_stale)

        finished = []
        winner = None
        while len(finished) < 2:
            attempt = results.get()
            finished.append(attempt)
            if attempt.succeeded:
                winner = attempt
                break
        if winner is None:
            winner = primary
        loser = duplicate if winner is primary else primary

        now = time.monotonic()
        if winner.succeeded:
            pending = '' if loser in finished else ', other still pending'
            log(f'[REST] Hedge outcome: {winner.label} request won '
                f'({now - winner.started:.2f}s after it was sent{pending})')
        else:
            log('[REST] Hedge outcome: both requests failed; using the primary result')
        loser.discard()
        self._checkin(winner.connection)
        if winner.error is not None:
            raise winner.error
        return winner.response

    def _hedge_delay(self, audio_seconds):
        """Configured hedge delay for this take, or None when hedging is off (the default)."""
        if self.config.get_setting('rest_hedge_enabled', False) is not True:
            return None
        override = self.config.get_setting('rest_hedge_delay', None)
        if override is None:
            return hedge_delay_for(audio_seconds)
        if isinstance(override, bool) or not isinstance(override, (int, float)) or override <= 0:
            log('WARNING: rest_hedge_delay must be a positive number of seconds; using the automatic delay')
            return hedge_delay_for(audio_seconds)
        return float(override)

    @staticmethod
    def _downsample_for_upload(audio_data, sample_rate):
        """Return ``(audio, rate)`` at no more than UPLOAD_SAMPLE_RATE.

        Audio already at or below the upload rate is returned unchanged. If
        resampling fails the original audio is uploaded at its own rate, so a
        size optimization can never cost the user their transcript.
        """
        if sample_rate <= UPLOAD_SAMPLE_RATE:
            return audio_data, sample_rate
        try:
            return resample_audio(audio_data, sample_rate, UPLOAD_SAMPLE_RATE), UPLOAD_SAMPLE_RATE
        except Exception as exc:
            log(f'WARNING: [REST] Uploading {sample_rate}Hz audio; downsampling failed: {exc}')
            return audio_data, sample_rate

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000,
                         language_override: Optional[str] = None, *,
                         recover_timeout=False, manual_retry=False) -> str:
        """
        Transcribe audio using remote REST API endpoint

        Args:
            audio_data: NumPy array of audio samples (float32)
            sample_rate: Sample rate of the audio data
            language_override: Optional language code to override config language

        Returns:
            Transcribed text string
        """
        text = self._transcribe_request(audio_data, sample_rate, language_override,
                                        recover_timeout=recover_timeout, manual_retry=manual_retry)
        cleaned, loops = collapse_repetition_loops(text)
        if not loops:
            return text
        log(f'WARNING: [REST] Transcript stuck in a repetition loop ({loops} run(s), '
            f'{len(text)} chars)')
        provider_id = self.config.get_setting('rest_api_provider')
        # A looping decoder usually escapes with some sampling randomness. One
        # extra billed request, only for a transcript that is already unusable.
        if not manual_retry and self._provider_request_format(provider_id) != 'assemblyai-dictation':
            log(f'[REST] Retrying once with temperature={LOOP_RETRY_TEMPERATURE}')
            retry = self._transcribe_request(audio_data, sample_rate, language_override,
                                             extra_fields={'temperature': LOOP_RETRY_TEMPERATURE})
            retry_cleaned, retry_loops = collapse_repetition_loops(retry)
            if retry and not retry_loops:
                log(f'[REST] Retry returned a clean transcript ({len(retry)} chars)')
                return retry
            if retry and len(retry_cleaned) > len(cleaned):
                cleaned = retry_cleaned
        log(f'[REST] Delivering the transcript with repeated runs collapsed ({len(cleaned)} chars)')
        return cleaned

    def _transcribe_request(self, audio_data: np.ndarray, sample_rate: int = 16000,
                            language_override: str | None = None, *,
                            recover_timeout=False, manual_retry=False, extra_fields=None) -> str:
        """Send one take to the endpoint chain and return its transcript.

        ``extra_fields`` are added to the form body last, overriding rest_body.
        """
        requests = self._requests_client()
        try:
            # Tracks the endpoint being attempted so outer failure handlers can
            # name it safely; stays None if an error precedes the attempt loop.
            request_url = None

            # Get REST endpoint configuration
            endpoint_url = self.config.get_setting('rest_endpoint_url')
            
            # Retrieve API key: prefer credential manager, fall back to config for backward compatibility
            api_key = None
            provider_id = self.config.get_setting('rest_api_provider')
            if provider_id:
                api_key = get_credential(provider_id)
                if not api_key:
                    log(f'WARNING: [REST] Provider {provider_id} configured but API key not found in credential store')
            else:
                # Backward compatibility: check for old rest_api_key in config
                api_key = self.config.get_setting('rest_api_key')
            
            timeout = self.config.get_setting('rest_timeout', 30)
            rest_headers = self.config.get_setting('rest_headers', {})
            rest_body = self.config.get_setting('rest_body', {})

            if not isinstance(rest_headers, dict):
                log('WARNING: rest_headers must be an object/dict; ignoring invalid value')
                rest_headers = {}

            if not isinstance(rest_body, dict):
                log('WARNING: rest_body must be an object/dict; ignoring invalid value')
                rest_body = {}

            extra_headers = {}
            for key, value in rest_headers.items():
                if value is None:
                    continue
                try:
                    extra_headers[str(key)] = str(value)
                except Exception:
                    log(f'WARNING: Skipping non-serializable rest_headers entry: {key}')

            extra_body = {}
            for key, value in rest_body.items():
                if value is None:
                    continue
                try:
                    key_str = str(key)
                except Exception:
                    log(f'WARNING: Skipping rest_body entry with non-stringable key: {key}')
                    continue

                # requests sends a flat list as repeated form fields (e.g. ElevenLabs keyterms).
                if isinstance(value, list) and not any(isinstance(item, (dict, list)) for item in value):
                    extra_body[key_str] = value
                    continue

                if isinstance(value, (dict, list, tuple, set)):
                    log(f'WARNING: rest_body values must be scalars or flat arrays (key: {key_str}); skipping entry')
                    continue

                extra_body[key_str] = value

            if not endpoint_url:
                raise ValueError('REST endpoint URL not configured')

            endpoint_urls = self._resolve_endpoints(endpoint_url)

            # Extract model information from rest_body if available (before processing)
            model_info = rest_body.get('model') if isinstance(rest_body, dict) else None

            if model_info:
                log_msg = f'[REST API] {redact_url(endpoint_url)} - model: {model_info}'
            else:
                log_msg = f'[REST API] {redact_url(endpoint_url)}'

            log(log_msg)

            # Convert audio to WAV format
            audio_duration = len(audio_data) / sample_rate
            capture_rate = sample_rate
            audio_data, sample_rate = self._downsample_for_upload(audio_data, sample_rate)
            wav_bytes = self._numpy_to_wav_bytes(audio_data, sample_rate)
            rate_note = f' (from {capture_rate}Hz)' if sample_rate != capture_rate else ''
            log(f'[REST] Audio: {audio_duration:.2f}s @ {sample_rate}Hz{rate_note}, {len(wav_bytes)} bytes')

            # Prepare the request
            files = {'file': ('audio.wav', wav_bytes, 'audio/wav')}

            headers = {'Accept': 'application/json'}
            headers.update(extra_headers)
            # Providers such as ElevenLabs take the bare key in their own header.
            key_header = self._provider_key_header(provider_id)
            header_names = {key.lower() for key in headers.keys()}
            # An auth header set explicitly in rest_headers wins over the stored key:
            # adding a second one makes providers like ElevenLabs reject the request.
            if api_key and not header_names & self._auth_header_names(provider_id):
                if key_header:
                    headers[key_header] = api_key
                else:
                    headers['Authorization'] = f'Bearer {api_key}'
            # requests drops Authorization on cross-host redirects but keeps custom
            # headers, so a provider key header must never follow a redirect.
            allow_redirects = key_header is None

            # Add language parameter if configured
            data = extra_body.copy()
            # Use language_override if provided, otherwise get from config
            language = language_override if language_override is not None else self.config.get_setting('language', None)
            dictation = self._provider_request_format(provider_id) == 'assemblyai-dictation'
            if dictation:
                # Dictation takes no prompt field; vocabulary goes in rest_body as keyterms_prompt.
                files, data = self._assemblyai_dictation_parts(wav_bytes, data, language)
                if 'config' in files:
                    config_keys = ', '.join(sorted(json.loads(files['config'][1])))
                    log(f'[REST] Dictation config: {config_keys}')
            else:
                # A value pinned in rest_body wins, as before.
                language_field = self._provider_language_field(provider_id)
                if language and language_field not in data:
                    data[language_field] = language

                # Fill prompt from config - use language-specific prompt if available
                if 'prompt' not in data:
                    whisper_prompt, _ = self.resolve_whisper_prompt(language)
                    if whisper_prompt:
                        data['prompt'] = whisper_prompt
                if extra_fields:
                    data.update(extra_fields)

            # Log request parameters for debugging
            if data:
                # Sanitize - don't log full prompt, just keys
                param_summary = ', '.join(
                    f'{k}=[{len(v)} items]' if isinstance(v, list)
                    else f'{k}={v[:20] + "..." if isinstance(v, str) and len(v) > 20 else v}'
                    for k, v in data.items())
                log(f'[REST] Request params: {param_summary}')

            request = {'files': files, 'data': data, 'headers': headers,
                       'timeout': timeout, 'allow_redirects': allow_redirects}
            # One hedge per take, whichever endpoint it lands on.
            hedge = {'delay': self._hedge_delay(audio_duration)}

            # Send the request, advancing to the next endpoint only when the
            # server never got the audio (connection errors, including connect
            # timeouts) or refused it (HTTP 429/5xx). A read timeout means the
            # server may still be transcribing; retrying would bill it twice.
            for index, request_url in enumerate(endpoint_urls):
                has_fallback = not manual_retry and index + 1 < len(endpoint_urls)
                try:
                    log(f'[REST] Sending request to {redact_url(request_url)}...')
                    start_time = time.time()
                    if manual_retry:
                        # One deliberate upload. No stale pool retry, hedge,
                        # fallback, or redirect that could replay the body.
                        request['allow_redirects'] = False
                        with self._new_session() as session:
                            response = _post_with_diagnostics(session, request_url, request, 'manual-retry')
                    else:
                        response = self._send(request_url, request, hedge,
                                              label=f'fallback-{index}' if index else 'primary',
                                              retry_stale=not recover_timeout)
                    response_time = time.time() - start_time
                    log(f'[REST] Response received in {response_time:.2f}s (status: {response.status_code})')
                except requests.exceptions.ConnectionError as exc:
                    # A disconnect may follow a complete upload. A new POST
                    # could charge twice even when the first socket was pooled.
                    before_upload = isinstance(exc, requests.exceptions.ConnectTimeout) or (
                        exc.args and isinstance(exc.args[0], requests.packages.urllib3.exceptions.MaxRetryError)
                        and isinstance(exc.args[0].reason, requests.packages.urllib3.exceptions.NewConnectionError))
                    if recover_timeout and not before_upload:
                        raise
                    if not has_fallback:
                        raise
                    log(f'WARNING: [REST] Could not reach {redact_url(request_url)} '
                        f'({_safe_error(exc)}); trying fallback endpoint')
                    continue

                # Check for HTTP errors
                if response.status_code != 200:
                    retryable = response.status_code == 429 or response.status_code >= 500
                    if retryable and has_fallback:
                        log(f'WARNING: [REST] Status {response.status_code} from {redact_url(request_url)}; trying fallback endpoint')
                        # Release the discarded response body before the retry.
                        response.close()
                        continue
                    error_msg = f'REST API returned status {response.status_code}'
                    try:
                        error_detail = response.json()
                        error_msg += f': {error_detail}'
                    except Exception:
                        error_msg += f': {response.text[:200]}'
                    log(f'ERROR: {error_msg}')
                    return ''

                # Parse the response
                try:
                    result = response.json()
                except Exception as json_err:
                    # Show raw response for debugging
                    raw_body = response.text[:500] if response.text else '(empty)'
                    log(f'ERROR: Failed to parse JSON response: {json_err}')
                    log(f'[REST] Raw response body: {raw_body}')
                    log(f'[REST] Content-Type: {response.headers.get("Content-Type", "not set")}')
                    return ''

                # Try common response formats
                transcription = ''
                # Dictation returns the cleaned-up text in llm_response, empty when the rewrite failed.
                if dictation and isinstance(result.get('llm_response'), str) and result['llm_response'].strip():
                    transcription = result['llm_response']
                elif 'text' in result:
                    transcription = result['text']
                elif 'transcription' in result:
                    transcription = result['transcription']
                elif 'result' in result:
                    transcription = result['result']
                else:
                    log(f'ERROR: Unexpected response format: {result}')
                    return ''

                log(f'[REST] Transcription received ({len(transcription)} chars)')
                return transcription.strip()

        except requests.exceptions.Timeout as exc:
            if recover_timeout:
                raise TimeoutError("REST transcription timed out") from exc
            log(f'ERROR: REST API request timed out after {timeout}s at {redact_url(request_url) or "<unknown>"}')
            return ''
        except requests.exceptions.ConnectionError as exc:
            if recover_timeout:
                raise ConnectionError("REST connection lost") from exc
            log(f'ERROR: Failed to connect to REST API at {redact_url(request_url) or "<unknown>"}: '
                f'{_safe_error(exc)}')
            return ''
        except requests.exceptions.RequestException as exc:
            log(f'ERROR: REST API request failed at {redact_url(request_url) or "<unknown>"}: '
                f'{_safe_error(exc)}')
            return ''
        except Exception as exc:
            log(f'ERROR: REST transcription failed: {_safe_error(exc)}')
            return ''
