document.addEventListener('DOMContentLoaded', () => {
    // Server-side configuration is embedded as a JSON data block (see index.html).
    try {
        window.APP_CONFIG = JSON.parse(document.getElementById('app-config').textContent);
    } catch (e) {
        console.error('Could not read app configuration:', e);
        window.APP_CONFIG = {};
    }

    // --- Constants ---
    const CHUNK_SIZE = 5 * 1024 * 1024; // 5 MB chunks
    const CHUNK_ATTEMPTS = 4; // a chunk is retried after network errors and 5xx responses
    const MAX_PARALLEL_UPLOADS = 3; // more files wait in a queue, so the first ones finish (and start processing) sooner
    const API_BASE = (window.APP_CONFIG && window.APP_CONFIG.api_base) ? window.APP_CONFIG.api_base.replace(/\/$/, '') : '';
    const UPLOAD_LIMITS = window.APP_CONFIG.uploadLimits || {};
    const ACTIVE_STATUSES = new Set(['pending', 'processing']);
    const FINAL_STATUSES = new Set(['completed', 'failed', 'cancelled']);

    // Polling: only jobs changed since the newest update seen so far are fetched. The overlap
    // re-fetches the last few seconds, so a job whose update was committed late is not missed.
    const POLL_MIN_MS = 1500;
    const POLL_MAX_MS = 6000; // the interval grows towards this while nothing changes
    const POLL_ERROR_MAX_MS = 30000;
    const POLL_OVERLAP_MS = 15000;

    // --- User Locale ---
    // Browsers can report locale tags Intl rejects (e.g. "en-US@posix"), which would make every
    // toLocaleString() call throw and the job history fail to render; fall back to the default locale.
    const USER_LOCALE = (() => {
        try {
            const locale = navigator.language || 'en-US';
            new Intl.DateTimeFormat(locale);
            return locale;
        } catch (e) {
            return undefined;
        }
    })();
    const USER_TIMEZONE = Intl.DateTimeFormat().resolvedOptions().timeZone;
    const DATETIME_FORMAT_OPTIONS = {
        year: 'numeric', month: 'short', day: 'numeric',
        hour: 'numeric', minute: '2-digit', timeZone: USER_TIMEZONE,
    };

    // --- Element Selectors ---
    const appContainer = document.getElementById('app-container');
    const loginContainer = document.getElementById('login-container');
    const loginButton = document.getElementById('login-button');

    // Main form elements
    const mainFileInput = document.getElementById('main-file-input');
    const fileQueue = document.getElementById('file-queue');
    const dropZone = document.querySelector('.file-drop-zone');
    const workspace = document.querySelector('main');
    const viewButtons = document.querySelectorAll('.mobile-switch button');
    const toolTabs = document.querySelectorAll('.tool-tabs button');
    const selectedFiles = [];
    const mainOutputFormatSelect = document.getElementById('main-output-format-select');
    const mainModelSizeSelect = document.getElementById('main-model-size-select');
    const mainWhisperLanguageSelect = document.getElementById('main-whisper-language-select');
    const mainTtsModelSelect = document.getElementById('main-tts-model-select');
    const mainOcrLanguageSelect = document.getElementById('main-ocr-language-select');
    const startConversionBtn = document.getElementById('start-conversion-btn');
    const startOcrBtn = document.getElementById('start-ocr-btn');
    const startTranscriptionBtn = document.getElementById('start-transcription-btn');
    const startTtsBtn = document.getElementById('start-tts-btn');
    const toolButtons = {
        conversion: startConversionBtn, ocr: startOcrBtn, transcription: startTranscriptionBtn, tts: startTtsBtn,
        pdf: document.getElementById('start-pdf-btn'), split_text: document.getElementById('start-split-btn'),
    };
    // Only on the page when transcribing links is enabled.
    const urlInput = document.getElementById('main-url-input');
    const startUrlTranscriptionBtn = document.getElementById('start-url-transcription-btn');

    const downloadSelectedBtn = document.getElementById('download-selected-btn');
    const deleteSelectedBtn = document.getElementById('delete-selected-btn');
    const selectAllJobsCheckbox = document.getElementById('select-all-jobs');
    const historyActions = document.getElementById('history-actions');
    const jobListBody = document.getElementById('job-list-body');
    const rowMenu = document.getElementById('row-menu');
    const historySearchInput = document.getElementById('history-search-input');
    const historyStatusFilter = document.getElementById('history-status-filter');
    const historyTaskFilter = document.getElementById('history-task-filter');
    const historyPagination = document.getElementById('history-pagination');
    const loadMoreJobsBtn = document.getElementById('load-more-jobs-btn');

    // Preview dialog elements
    const previewDialog = document.getElementById('preview-dialog');
    const previewDialogFilename = document.getElementById('preview-dialog-filename');
    const previewDialogContent = document.getElementById('preview-dialog-content');
    const previewDialogNote = document.getElementById('preview-dialog-note');
    const previewDialogEditor = document.getElementById('preview-dialog-editor');
    const previewDialogMedia = document.getElementById('preview-dialog-media');
    const previewSaveBtn = document.getElementById('preview-save-btn');
    const previewEditPagesBtn = document.getElementById('preview-edit-pages-btn');
    const previewCopyBtn = document.getElementById('preview-copy-btn');
    const previewDownloadLink = document.getElementById('preview-download-link');
    const previewCloseBtn = document.getElementById('preview-close-btn');

    // Drag and Drop Elements
    const actionDialog = document.getElementById('action-dialog');
    const dialogTitle = document.getElementById('dialog-title');
    const dialogDescription = document.getElementById('dialog-description');
    const dialogInitialView = document.getElementById('dialog-initial-actions');
    const dialogConvertView = document.getElementById('dialog-convert-view');
    const dialogOcrView = document.getElementById('dialog-ocr-view');
    const dialogTranscribeView = document.getElementById('dialog-transcribe-view');
    const dialogTtsView = document.getElementById('dialog-tts-view');
    const dialogConvertBtn = document.getElementById('dialog-action-convert');
    const dialogOcrBtn = document.getElementById('dialog-action-ocr');
    const dialogTranscribeBtn = document.getElementById('dialog-action-transcribe');
    const dialogTtsBtn = document.getElementById('dialog-action-tts');
    const dialogPdfBtn = document.getElementById('dialog-action-pdf');
    const dialogSplitBtn = document.getElementById('dialog-action-split');
    const dialogPdfView = document.getElementById('dialog-pdf-view');
    const dialogSplitView = document.getElementById('dialog-split-view');
    const dialogCancelBtn = document.getElementById('dialog-action-cancel');
    const dialogStartConversionBtn = document.getElementById('dialog-start-conversion');
    const dialogStartOcrBtn = document.getElementById('dialog-start-ocr');
    const dialogStartTranscriptionBtn = document.getElementById('dialog-start-transcription');
    const dialogStartTtsBtn = document.getElementById('dialog-start-tts');
    const dialogBackBtn = document.getElementById('dialog-back');
    const dialogBackOcrBtn = document.getElementById('dialog-back-ocr');
    const dialogBackTranscribeBtn = document.getElementById('dialog-back-transcribe');
    const dialogBackTtsBtn = document.getElementById('dialog-back-tts');
    const dialogOutputFormatSelect = document.getElementById('dialog-output-format-select');
    const dialogOcrLanguageSelect = document.getElementById('dialog-ocr-language-select');
    const dialogModelSizeSelect = document.getElementById('dialog-model-size-select');
    const dialogWhisperLanguageSelect = document.getElementById('dialog-whisper-language-select');
    const dialogTtsModelSelect = document.getElementById('dialog-tts-model-select');

    // --- State Variables ---
    let conversionChoices = null;
    let transcriptionChoices = null;
    let whisperLanguageChoices = null;
    let ttsChoices = null;
    let ocrLanguageChoices = null;
    let dialogConversionChoices = null;
    let dialogOcrLanguageChoices = null;
    let dialogModelSizeChoices = null;
    let dialogWhisperLanguageChoices = null;
    let dialogTtsChoices = null;
    let ocrLanguagesCache = [];
    let ocrDefaultLanguages = ['eng'];
    let ttsModelsCache = [];
    let stagedFiles = null;
    let stagedJob = null; // the action dialog is open for the result of this job, not for files
    let previewedJob = null;
    let pdfEditor = null;
    const pdfActionChoices = {}; // by prefix: main form and dialog
    let sessionExpired = false;

    // Job history: id -> { job, signature } of every rendered job.
    const HISTORY_PAGE_SIZE = 50;
    const PREFS_STORAGE_KEY = 'filewizard.prefs.v1';
    const TRIVIAL_PREVIEWS = new Set([
        'Successfully converted file.',
        'Successfully generated audio.',
        'Successfully created academic PDF.',
    ]);
    const PREVIEW_EXTENSIONS = new Set(window.APP_CONFIG.previewExtensions || []);
    // Font Awesome characters
    const STATUS_ICONS = {
        completed: '\uf058', failed: '\uf06a', cancelled: '\uf05e', pending: '\uf017',
        queued: '\uf017', processing: '\uf110', uploading: '\uf093',
    };
    const TASK_LABELS = {
        academic_pandoc: 'Academic PDF', tts: 'Synthesize Speech', unzip: 'Unpack ZIP', pdf: 'PDF Tools', split_text: 'Split Text',
        ocr: 'OCR', 'ocr-image': 'OCR', conversion: 'Convert', transcription: 'Transcription',
    };
    const PDF_ACTIONS = { edit: 'Arrange or merge pages', split: 'Split into files', rotate: 'Rotate', compress: 'Compress' };
    const PDF_BUTTONS = { edit: 'Open Editor', split: 'Split PDF', rotate: 'Rotate PDF', compress: 'Compress PDF' };
    const TEXT_EXTENSIONS = ['.txt', '.md', '.markdown'];
    const MEDIA_EXTENSION_RE = /\.(mp3|wav|m4a|m4b|aac|flac|ogg|opus|wma|mp4|m4v|mkv|webm|mov|avi|aiff?|ac3|eac3|mka|caf|mp2|au|ape|gsm|wmv|flv|ogv|3gp|mpe?g|ts|m2ts|mts|vob|f4v|mxf)$/;
    const renderedJobs = new Map();
    let newestUpdateMs = null; // newest updated_at seen, the cursor for incremental polling
    let historyOffset = 0;
    let historyHasMore = false;
    let historyLoadingMore = false;
    let historyFilters = { q: '', status: '', task_type: '' };
    let filterDebounceTimer = null;
    let pollTimer = null;
    let pollInFlight = false;
    let pollDelay = POLL_MIN_MS;
    let pollErrors = 0;

    // --- Saved UI Preferences (localStorage) ---
    function loadPrefs() {
        try {
            const raw = window.localStorage.getItem(PREFS_STORAGE_KEY);
            if (!raw) return {};
            const parsed = JSON.parse(raw);
            return parsed && typeof parsed === 'object' ? parsed : {};
        } catch (e) {
            return {};
        }
    }

    function savePrefs(patch) {
        try {
            const next = { ...loadPrefs(), ...patch };
            window.localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(next));
        } catch (e) {
            // Ignore storage quota or private-mode restrictions
        }
    }

    // Uploads: waiting entries and the number currently transferring.
    const uploadQueue = [];
    const uploadsById = new Map();
    let activeUploads = 0;

    // --- Core Functions ---

    function apiUrl(path) {
        if (!path) return API_BASE || '/';
        return path.startsWith('/') ? `${API_BASE}${path}` : `${API_BASE}/${path}`;
    }

    async function authFetch(url, options = {}) {
        if (typeof url === 'string' && url.startsWith('/')) {
            url = apiUrl(url);
        }
        options = { credentials: 'include', ...options };
        options.headers = { Accept: 'application/json', ...options.headers };

        const response = await fetch(url, options);
        if (response.status === 401) {
            if (!sessionExpired) { // parallel requests would otherwise each show the alert
                sessionExpired = true;
                alert('Your session has expired. You will be redirected to the login page.');
                window.location.href = apiUrl('/login');
            }
            throw new Error('Session expired');
        }
        return response;
    }

    async function errorDetail(response, fallback) {
        const data = await response.json().catch(() => ({}));
        return (typeof data.detail === 'string' && data.detail) || fallback || `Request failed (HTTP ${response.status})`;
    }

    function sleep(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    function formatBytes(bytes, decimals = 1) {
        if (!+bytes) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return `${parseFloat((bytes / Math.pow(k, i)).toFixed(dm))} ${sizes[i]}`;
    }

    // Escape a value for safe interpolation into HTML text or a quoted attribute.
    // Every server- or user-controlled string (file names, tool error output, ...) must go through this.
    function escapeHtml(value) {
        return String(value ?? '').replace(/[&<>"']/g, ch => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
        }[ch]));
    }

    function getFileExtension(filename) {
        const dot = filename.lastIndexOf('.');
        return dot > 0 ? filename.slice(dot).toLowerCase() : '';
    }

    // --- Connection status (bottom bar) ---
    function updateConnectionStatus() {
        const statusDot = document.getElementById('status-indicator');
        const statusText = document.getElementById('status-text');
        if (!statusDot || !statusText) return;
        let state = 'idle', text = 'Up to date';
        if (pollErrors > 0) {
            state = 'error'; text = 'Connection lost – retrying…';
        } else if (hasActiveJobs()) {
            state = 'connected'; text = document.hidden ? 'Paused while in background' : 'Live updates';
        }
        statusDot.className = `status-dot ${state}`;
        statusText.textContent = text;
    }

    // --- Job polling ---
    function hasActiveJobs() {
        for (const { job } of renderedJobs.values()) {
            if (ACTIVE_STATUSES.has(job.status)) return true;
        }
        return false;
    }

    function schedulePoll(delay) {
        clearTimeout(pollTimer);
        pollTimer = null;
        updateConnectionStatus();
        // Nothing to watch, or the tab is hidden (polling resumes when it becomes visible again).
        if (pollInFlight || document.hidden || (!hasActiveJobs() && pollErrors === 0)) return;
        pollTimer = setTimeout(pollForJobUpdates, delay);
    }

    // Poll soon, e.g. after a job was submitted or cancelled.
    function requestPoll(delay = POLL_MIN_MS) {
        pollDelay = POLL_MIN_MS;
        schedulePoll(delay);
    }

    function hasActiveHistoryFilters() {
        return Boolean(historyFilters.q || historyFilters.status || historyFilters.task_type);
    }

    function jobMatchesFilters(job) {
        if (!hasActiveHistoryFilters()) return true;
        if (job.parent_job_id) {
            // Sub-jobs belong to their parent batch row; only render if the parent is shown.
            return renderedJobs.has(job.parent_job_id);
        }
        if (historyFilters.status && job.status !== historyFilters.status) return false;
        if (historyFilters.task_type) {
            const tt = historyFilters.task_type;
            if (tt === 'ocr' && job.task_type !== 'ocr' && job.task_type !== 'ocr-image') return false;
            else if (tt === 'conversion' && job.task_type !== 'conversion' && job.task_type !== 'academic_pandoc') return false;
            else if (tt !== 'ocr' && tt !== 'conversion' && job.task_type !== tt) return false;
        }
        if (historyFilters.q) {
            const hay = String(job.original_filename || '').toLowerCase();
            if (!hay.includes(historyFilters.q.toLowerCase())) return false;
        }
        return true;
    }

    function buildJobsUrl({ offset = 0, limit = HISTORY_PAGE_SIZE } = {}) {
        const params = new URLSearchParams();
        params.set('offset', String(offset));
        params.set('limit', String(limit));
        if (historyFilters.status) params.set('status', historyFilters.status);
        if (historyFilters.task_type) params.set('task_type', historyFilters.task_type);
        if (historyFilters.q) params.set('q', historyFilters.q);
        return `/jobs?${params.toString()}`;
    }

    function updatePaginationControls() {
        if (!historyPagination || !loadMoreJobsBtn) return;
        historyPagination.style.display = historyHasMore ? 'flex' : 'none';
        loadMoreJobsBtn.disabled = historyLoadingMore;
        loadMoreJobsBtn.textContent = historyLoadingMore ? 'Loading…' : 'Load More';
    }

    function syncEmptyHistoryRow() {
        const existing = document.getElementById('jobs-empty-row');
        const hasVisibleRows = renderedJobs.size > 0 || jobListBody.querySelector('.upload-row');
        if (hasVisibleRows) {
            if (existing) existing.remove();
            return;
        }
        if (hasActiveHistoryFilters() && !existing) {
            const tr = document.createElement('tr');
            tr.id = 'jobs-empty-row';
            tr.className = 'history-empty-row';
            const td = document.createElement('td');
            td.colSpan = 7;
            td.textContent = 'No matching jobs found.';
            tr.appendChild(td);
            jobListBody.appendChild(tr);
        } else if (!hasActiveHistoryFilters() && existing) {
            existing.remove();
        }
    }

    async function pollForJobUpdates() {
        pollTimer = null;
        if (pollInFlight) return;
        pollInFlight = true;
        let changed = 0;
        try {
            const url = newestUpdateMs === null
                ? buildJobsUrl({ offset: 0, limit: HISTORY_PAGE_SIZE })
                : `/jobs?since=${encodeURIComponent(new Date(newestUpdateMs - POLL_OVERLAP_MS).toISOString())}`;
            const response = await authFetch(url);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const updates = await response.json();
            const filtered = updates.filter(job => renderedJobs.has(job.id) || jobMatchesFilters(job));
            changed = renderJobs(filtered);
            pollErrors = 0;
        } catch (error) {
            if (error.message === 'Session expired') {
                pollInFlight = false;
                return;
            }
            pollErrors++;
            console.error('Job polling failed:', error);
        } finally {
            pollInFlight = false;
        }
        if (pollErrors > 0) {
            pollDelay = Math.min(POLL_ERROR_MAX_MS, POLL_MIN_MS * 2 ** pollErrors);
        } else {
            pollDelay = changed > 0 ? POLL_MIN_MS : Math.min(POLL_MAX_MS, Math.round(pollDelay * 1.5));
        }
        schedulePoll(pollDelay);
    }

    document.addEventListener('visibilitychange', () => {
        if (!document.hidden) requestPoll(0); // catch up right away
        else updateConnectionStatus();
    });

    // --- Job rendering ---
    function processedBasename(job) {
        return job.processed_filepath ? job.processed_filepath.split(/[\\\/]/).pop() : '';
    }

    function formatJobDate(job) {
        return new Date(job.created_at).toLocaleString(USER_LOCALE, DATETIME_FORMAT_OPTIONS);
    }

    function fileSizeHtml(job) {
        const input = job.input_filesize == null ? '-' : formatBytes(job.input_filesize);
        const output = job.status === 'completed' && job.output_filesize != null ? ' → ' + formatBytes(job.output_filesize) : '';
        return `<span class="input-size">${escapeHtml(input)}</span>${escapeHtml(output)}`;
    }

    function hasUsefulPreview(job) {
        if (!job || job.status !== 'completed' || typeof job.result_preview !== 'string') return false;
        const text = job.result_preview.trim();
        return text.length > 0 && !TRIVIAL_PREVIEWS.has(text);
    }

    function jobSignature(job) {
        return [job.status, job.progress, job.updated_at, job.error_message, job.output_filesize, job.processed_filepath, job.result_preview, job.original_filename].join('|');
    }

    // Name of the file a job produces, also before it is finished: "talk.mp3" transcribed is "talk.txt".
    function resultName(job) {
        const extension = getFileExtension(processedBasename(job)) || (job.task_type === 'transcription' ? '.txt' : '');
        const name = job.original_filename || 'result';
        const stem = /^https?:/.test(name) ? 'recording' : name.replace(/\.[^.]*$/, '') || name;
        return `${stem}${extension}`;
    }

    function canContinue(job) {
        return job.task_type !== 'unzip' && (ACTIVE_STATUSES.has(job.status) || (job.status === 'completed' && Boolean(job.processed_filepath)))
            && continuationTasks(job).length > 0;
    }

    function canPreview(job) {
        return job.task_type !== 'unzip' && job.status === 'completed' && PREVIEW_EXTENSIONS.has(getFileExtension(processedBasename(job)));
    }

    function taskLabelHtml(job) {
        const full = (job.source_job_id ? '↳ ' : '') + plainTaskTypeLabel(job);
        const short = job.task_type === 'conversion' && job.processed_filepath
            ? '→ ' + job.processed_filepath.split('.').pop().toUpperCase()
            : ({ academic_pandoc: '→ PDF', tts: 'TTS', unzip: 'ZIP', pdf: 'PDF', split_text: 'Split',
                conversion: 'Convert', transcription: 'ASR' })[job.task_type] || full;
        return `<span class="task-full">${escapeHtml(full)}</span><span class="task-short" aria-hidden="true" title="${escapeHtml(full)}">${escapeHtml(short)}</span>`;
    }

    function plainTaskTypeLabel(job) {
        if (job.task_type === 'conversion' && job.processed_filepath) {
            return `Convert to ${job.processed_filepath.split('.').pop().toUpperCase()}`;
        }
        if (TASK_LABELS[job.task_type]) return TASK_LABELS[job.task_type];
        return job.task_type ? job.task_type.charAt(0).toUpperCase() + job.task_type.slice(1) : '';
    }

    // Progress bar markup; `indeterminate` animates while a job reports no progress yet.
    function progressBarHtml(progress, indeterminate = false) {
        return `<div class="progress-bar-container"><div class="progress-bar${indeterminate ? ' indeterminate' : ''}" style="width: ${indeterminate ? 100 : progress}%"></div></div>`;
    }

    // Narrow screens show only the icon; the text stays there for screen readers.
    function statusBadgeHtml(status, label = status, title = label) {
        return `<span class="job-status-badge status-${escapeHtml(status)}" title="${escapeHtml(title)}"><i class="fa status-icon" aria-hidden="true">${STATUS_ICONS[status] || STATUS_ICONS.pending}</i><span class="status-label">${escapeHtml(label)}</span></span>`;
    }

    function statusCellHtml(job) {
        const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
        let html = statusBadgeHtml(job.status);
        if (ACTIVE_STATUSES.has(job.status) && job.task_type === 'unzip') {
            html += progressBarHtml(progress);
        } else if (job.status === 'processing') {
            html += progressBarHtml(progress, progress === 0);
        }
        return html;
    }

    // The ⋮ button of narrow screens, which stands for the buttons that have no room there.
    function menuButtonHtml(job) {
        return `<button type="button" class="menu-button" data-menu-job-id="${escapeHtml(job.id)}" title="More actions" aria-label="More actions" aria-haspopup="menu" aria-expanded="false"><i class="fa">&#xf142;</i></button>`;
    }

    function actionCellHtml(job) {
        const jobId = escapeHtml(job.id);
        const continueBtn = canContinue(job)
            ? `<button type="button" class="preview-button continue-button" data-continue-job-id="${jobId}" title="${job.status === 'completed' ? 'Use the result in another task' : 'Add a task for the result'}" aria-label="Continue with the result"><i class="fa">&#xf061;</i></button>`
            : '';
        if (ACTIVE_STATUSES.has(job.status)) {
            return `${continueBtn}<button type="button" class="cancel-button" data-job-id="${jobId}" title="Cancel" aria-label="Cancel"><i class="fa">&#xf00d;</i></button>${continueBtn && menuButtonHtml(job)}`;
        }
        if (job.status === 'completed') {
            const previewBtn = hasUsefulPreview(job) || canPreview(job)
                ? `<button type="button" class="preview-button" data-preview-job-id="${jobId}" title="Preview output" aria-label="Preview output"><i class="fa">&#xf06e;</i></button>`
                : '';
            if (job.task_type === 'unzip') {
                return `${previewBtn}<a href="${escapeHtml(apiUrl('/download/zip-batch') + '/' + encodeURIComponent(job.id))}" class="download-button" title="Download all results" aria-label="Download all results" download><i class="fa">&#xf019;</i><span class="button-text"> Batch</span></a>${menuButtonHtml(job)}`;
            }
            if (job.processed_filepath) {
                return `${previewBtn}${continueBtn}<a href="${escapeHtml(apiUrl('/download') + '/' + encodeURIComponent(processedBasename(job)))}" class="download-button" title="Download" aria-label="Download" download><i class="fa">&#xf019;</i></a>${menuButtonHtml(job)}`;
            }
            if (previewBtn) return previewBtn;
        } else if (job.status === 'failed') {
            return errorButtonHtml(job.error_message);
        }
        return '<span>-</span>';
    }

    // Opens the details row, where the whole message can be read.
    function errorButtonHtml(message) {
        return `<button type="button" class="error-button" title="${escapeHtml(message || 'Show details')}" aria-label="Show the error">Error</button>`;
    }

    // Every finished job can be selected (for deletion); only jobs with a result file can be downloaded.
    function checkboxHtml(job) {
        if (!FINAL_STATUSES.has(job.status)) return '';
        const downloadable = job.status === 'completed' && job.processed_filepath && job.task_type !== 'unzip';
        return `<label class="select-box"><input type="checkbox" class="job-checkbox" value="${escapeHtml(job.id)}"${downloadable ? ' data-downloadable="1"' : ''} aria-label="Select this job"></label>`;
    }

    function errorDetailHtml(message) {
        return `<div class="detail-item detail-wide">
                    <span class="detail-label">Error:</span>
                    <span class="detail-value error-text">${escapeHtml(message)}</span>
               </div>`;
    }

    function buildDetailsHtml(job) {
        const processedName = processedBasename(job);
        const downloadHtml = (processedName && job.status === 'completed' && job.task_type !== 'unzip')
            ? `<div class="detail-item detail-wide">
                    <span class="detail-label">Download:</span>
                    <a class="detail-value details-download-link" href="${escapeHtml(apiUrl('/download') + '/' + encodeURIComponent(processedName))}" download>${escapeHtml(processedName)}</a>
               </div>`
            : '';
        const source = job.source_job_id && renderedJobs.get(job.source_job_id);
        const sourceHtml = source
            ? `<div class="detail-item detail-wide">
                    <span class="detail-label">Input:</span>
                    <span class="detail-value">Result of ${escapeHtml(plainTaskTypeLabel(source.job))}, ${escapeHtml(source.job.original_filename || '')}</span>
               </div>`
            : '';
        const errorHtml = job.error_message ? errorDetailHtml(job.error_message) : '';
        return `
            <td colspan="7" class="job-details-content">
                <div class="job-details-grid">
                    ${errorHtml}
                    <div class="detail-item detail-wide">
                        <span class="detail-label">Full Filename:</span>
                        <span class="detail-value details-full-filename">${escapeHtml(job.original_filename || 'No filename')}</span>
                    </div>
                    <div class="detail-item">
                        <span class="detail-label">Submitted:</span>
                        <span class="detail-value details-submitted">${escapeHtml(formatJobDate(job))}</span>
                    </div>
                    <div class="detail-item">
                        <span class="detail-label">File Size:</span>
                        <span class="detail-value details-file-size">${fileSizeHtml(job)}</span>
                    </div>
                    <div class="detail-item">
                        <span class="detail-label">ID:</span>
                        <span class="detail-value details-id">${escapeHtml(String(job.id).substring(0, 8))}</span>
                    </div>
                    <div class="detail-item">
                        <span class="detail-label">Processed File:</span>
                        <span class="detail-value">${escapeHtml(processedName || 'Not available')}</span>
                    </div>
                    ${sourceHtml}
                    ${downloadHtml}
                </div>
            </td>
        `;
    }

    function cellValue(row, label) {
        return row.querySelector(`td[data-label="${label}"] .cell-value`);
    }

    // Only the leading part shrinks. Keep the final identifier and extension in view.
    function filenameParts(name) {
        const ext = name.match(/\.[a-z0-9]{1,12}$/i)?.[0] || '';
        const stem = Array.from(name.slice(0, name.length - ext.length));
        const tail = stem.splice(Math.max(stem.length - 8, Math.ceil(stem.length / 2)));
        return `<span class="file-stem"><span class="file-start">${escapeHtml(stem.join(''))}</span><span class="file-end">${escapeHtml(tail.join(''))}</span></span><span class="file-ext">${escapeHtml(ext)}</span>`;
    }

    // The name opens the details of a job, or the list of files of a ZIP batch.
    function fileNameHtml(job) {
        const name = job.original_filename || 'No filename';
        return `<button type="button" class="file-cell-content file-name-button" title="${escapeHtml(name)}" aria-expanded="false">${filenameParts(name)}</button>`;
    }

    function toggleDetails(row, open) {
        const detailsRow = document.getElementById(`${row.id}-details`);
        if (!detailsRow) return;
        const isOpen = detailsRow.classList.toggle('is-open', open);
        if (!row.classList.contains('parent-job')) row.querySelector('.file-name-button')?.setAttribute('aria-expanded', String(isOpen));
    }

    // --- The ⋮ menu of a row ---
    let rowMenuJobId = null;

    function rowMenuButton() {
        return rowMenuJobId && jobListBody.querySelector(`.menu-button[data-menu-job-id="${CSS.escape(rowMenuJobId)}"]`);
    }

    function closeRowMenu({ focusButton = false } = {}) {
        if (rowMenu.hidden) return;
        const button = rowMenuButton();
        rowMenu.hidden = true;
        rowMenuJobId = null;
        button?.setAttribute('aria-expanded', 'false');
        if (focusButton) button?.focus({ preventScroll: true });
    }

    function openRowMenu(button) {
        closeRowMenu();
        const job = renderedJobs.get(button.dataset.menuJobId)?.job;
        if (!job) return;
        rowMenuJobId = job.id;
        rowMenu.querySelector('[data-menu-action="preview"]').hidden = !(hasUsefulPreview(job) || canPreview(job));
        rowMenu.querySelector('[data-menu-action="continue"]').hidden = !canContinue(job);
        rowMenu.hidden = false;
        button.setAttribute('aria-expanded', 'true');
        // Below the button, or above it where the footer or the edge of the window is in the way.
        const anchor = button.getBoundingClientRect();
        const below = anchor.bottom + 4;
        const fits = below + rowMenu.offsetHeight <= document.querySelector('.status-bar').getBoundingClientRect().top;
        rowMenu.style.top = `${fits ? below : Math.max(8, anchor.top - 4 - rowMenu.offsetHeight)}px`;
        rowMenu.style.left = `${Math.max(8, anchor.right - rowMenu.offsetWidth)}px`;
        rowMenu.querySelector('button:not([hidden])').focus({ preventScroll: true });
    }

    function handleRowMenuClick(event) {
        const action = event.target.closest('button')?.dataset.menuAction;
        const jobId = rowMenuJobId;
        if (!action || !jobId) return;
        closeRowMenu({ focusButton: true });
        if (action === 'preview') openPreviewModal(jobId);
        else if (action === 'continue') showContinueDialog(jobId);
        else toggleDetails(document.getElementById(`job-${jobId}`));
    }

    function handleRowMenuKey(event) {
        const items = [...rowMenu.querySelectorAll('button:not([hidden])')];
        const at = items.indexOf(document.activeElement);
        const next = { ArrowDown: at + 1, ArrowUp: at - 1 + items.length, Home: 0, End: items.length - 1 }[event.key];
        if (next !== undefined) {
            event.preventDefault();
            items[next % items.length].focus();
        } else if (event.key === 'Tab') {
            closeRowMenu({ focusButton: true });
        }
    }

    function createJobRows(job, append = false) {
        const row = document.createElement('tr');
        row.id = `job-${job.id}`;
        if (job.parent_job_id) {
            row.classList.add('sub-job');
            row.dataset.parentId = job.parent_job_id;
        }
        if (job.task_type === 'unzip') row.classList.add('parent-job');

        const expanderHtml = job.task_type === 'unzip' ? '<span class="expander-arrow"></span>' : '';
        row.innerHTML = `
            <td data-label="Select"><span class="cell-value">${checkboxHtml(job)}</span></td>
            <td data-label="File"><span class="cell-value">${expanderHtml}${fileNameHtml(job)}</span></td>
            <td data-label="File Size"><span class="cell-value">${fileSizeHtml(job)}</span></td>
            <td data-label="Task"><span class="cell-value">${taskLabelHtml(job)}</span></td>
            <td data-label="Submitted"><span class="cell-value">${escapeHtml(formatJobDate(job))}</span></td>
            <td data-label="Status"><span class="cell-value status-cell-value">${statusCellHtml(job)}</span></td>
            <td data-label="Action" class="action-col"><span class="cell-value">${actionCellHtml(job)}</span></td>
        `;

        const detailsRow = document.createElement('tr');
        detailsRow.id = `job-${job.id}-details`;
        detailsRow.className = 'job-details-row';
        if (job.parent_job_id) detailsRow.dataset.parentId = job.parent_job_id;
        detailsRow.innerHTML = buildDetailsHtml(job);

        const parentRow = job.parent_job_id ? document.getElementById(`job-${job.parent_job_id}`) : null;
        if (parentRow) {
            // Sub-jobs go below their batch (after its details row and earlier sub-jobs), in submission order.
            let anchor = document.getElementById(`${parentRow.id}-details`) || parentRow;
            while (anchor.nextElementSibling && anchor.nextElementSibling.dataset.parentId === job.parent_job_id) {
                anchor = anchor.nextElementSibling;
            }
            anchor.after(row, detailsRow);
            if (parentRow.classList.contains('sub-jobs-visible')) row.classList.add('is-visible');
        } else if (append) {
            jobListBody.append(row, detailsRow);
        } else {
            jobListBody.prepend(row, detailsRow);
        }
    }

    // Updates only the cells whose content changed, so selections, open details and the
    // progress bar's transition survive a poll.
    function updateJobRows(row, job, previous) {
        const selectCell = cellValue(row, 'Select');
        const newCheckbox = checkboxHtml(job);
        if (selectCell && newCheckbox !== checkboxHtml(previous)) {
            const wasChecked = selectCell.querySelector('.job-checkbox')?.checked;
            selectCell.innerHTML = newCheckbox;
            const checkbox = selectCell.querySelector('.job-checkbox');
            if (checkbox && wasChecked) checkbox.checked = true;
        }
        if (job.original_filename !== previous.original_filename) {
            // A link is replaced by the title of the recording once it is downloaded.
            const nameButton = row.querySelector('.file-name-button');
            if (nameButton) {
                nameButton.title = job.original_filename || 'No filename';
                nameButton.innerHTML = filenameParts(nameButton.title);
            }
        }
        const sizeCell = cellValue(row, 'File Size');
        if (sizeCell) sizeCell.innerHTML = fileSizeHtml(job);
        const taskCell = cellValue(row, 'Task');
        if (taskCell) taskCell.innerHTML = taskLabelHtml(job);

        const statusCell = cellValue(row, 'Status');
        const newStatusHtml = statusCellHtml(job);
        const bar = statusCell && statusCell.querySelector('.progress-bar:not(.indeterminate)');
        if (bar && job.status === previous.status && Number(job.progress) > 0 && !newStatusHtml.includes('indeterminate')) {
            bar.style.width = `${Math.max(0, Math.min(100, Number(job.progress) || 0))}%`; // animates via CSS
        } else if (statusCell) {
            statusCell.innerHTML = newStatusHtml;
        }
        const actionCell = cellValue(row, 'Action');
        const newActionHtml = actionCellHtml(job);
        if (actionCell && newActionHtml !== actionCellHtml(previous)) actionCell.innerHTML = newActionHtml;

        const detailsRow = document.getElementById(`${row.id}-details`);
        if (detailsRow) detailsRow.innerHTML = buildDetailsHtml(job);
    }

    // Renders a job, creating or updating its rows. Returns true if anything changed.
    function renderJobRow(job, append = false) {
        if (!job || !job.id) return false;
        const updatedMs = Date.parse(job.updated_at);
        if (!Number.isNaN(updatedMs) && (newestUpdateMs === null || updatedMs > newestUpdateMs)) newestUpdateMs = updatedMs;

        const signature = jobSignature(job);
        const known = renderedJobs.get(job.id);
        const row = document.getElementById(`job-${job.id}`);
        if (known && row) {
            if (known.signature === signature) return false;
            updateJobRows(row, job, known.job);
        } else {
            createJobRows(job, append);
        }
        renderedJobs.set(job.id, { job, signature });
        return true;
    }

    // Renders a list of jobs. When append=false, oldest first so prepending puts newest on top;
    // when append=true (Load More), parents are appended newest-first below existing rows, then sub-jobs attach.
    function renderJobs(jobs, { append = false } = {}) {
        let ordered;
        if (append) {
            const parents = jobs.filter(j => !j.parent_job_id).sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
            const children = jobs.filter(j => j.parent_job_id).sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at));
            ordered = [...parents, ...children];
        } else {
            ordered = [...jobs].sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at));
        }
        let changed = 0;
        for (const job of ordered) {
            if (renderJobRow(job, append)) changed++;
        }
        syncEmptyHistoryRow();
        if (changed) handleSelectionChange();
        return changed;
    }

    function showPreviewText(text) {
        previewDialogContent.textContent = text;
        previewDialogContent.hidden = !text;
        previewCopyBtn.hidden = !text;
    }

    function showPreviewNote(text) {
        previewDialogNote.textContent = text;
        previewDialogNote.hidden = !text;
    }

    function previewIsChanged() {
        return !previewDialogEditor.hidden && previewDialogEditor.value !== previewDialogEditor.defaultValue;
    }

    async function openPreviewModal(jobId) {
        const entry = renderedJobs.get(jobId);
        if (!entry) return;
        const job = entry.job;
        previewedJob = job;
        previewDialogFilename.textContent = canPreview(job) ? resultName(job) : (job.original_filename || job.id);
        previewDialogEditor.hidden = previewDialogMedia.hidden = previewSaveBtn.hidden = previewEditPagesBtn.hidden = true;
        previewDialogMedia.replaceChildren();
        previewCopyBtn.textContent = 'Copy';
        if (job.task_type === 'unzip') {
            previewDownloadLink.href = apiUrl('/download/zip-batch') + '/' + encodeURIComponent(job.id);
        } else if (job.processed_filepath) {
            previewDownloadLink.href = apiUrl('/download') + '/' + encodeURIComponent(processedBasename(job));
        }
        previewDownloadLink.hidden = !(job.processed_filepath || job.task_type === 'unzip');
        previewDialog.classList.add('visible');
        const summary = hasUsefulPreview(job) ? job.result_preview : '';
        if (!canPreview(job)) {
            showPreviewNote('');
            showPreviewText(summary);
            return;
        }

        showPreviewText('');
        showPreviewNote('Loading…');
        const isCurrent = () => previewedJob === job && previewDialog.classList.contains('visible');
        try {
            const response = await authFetch(`/preview/${encodeURIComponent(job.id)}`);
            if (!response.ok) throw new Error(await errorDetail(response, 'The file could not be loaded.'));
            const info = await response.json();
            if (!isCurrent()) return;
            showPreviewNote('');
            showPreviewContent(job, info, summary);
        } catch (error) {
            if (isCurrent() && error.message !== 'Session expired') showPreviewNote(error.message);
        }
    }

    function showPreviewContent(job, info, summary) {
        const jobUrl = apiUrl(`/preview/${encodeURIComponent(job.id)}`);
        if (info.kind === 'text') {
            previewDialogEditor.value = previewDialogEditor.defaultValue = info.text;
            previewDialogEditor.readOnly = info.truncated;
            previewDialogEditor.hidden = previewCopyBtn.hidden = false;
            previewDialogEditor.scrollTop = 0;
            previewSaveBtn.hidden = info.truncated;
            previewSaveBtn.disabled = true;
            if (info.truncated) showPreviewNote('This is the beginning of the file. It is too large to edit here.');
            return;
        }
        if (info.kind === 'pdf') {
            for (let page = 1; page <= info.pages; page++) {
                const image = document.createElement('img');
                image.className = 'preview-page';
                image.loading = 'lazy';
                image.alt = `Page ${page} of ${info.pages}`;
                image.src = `${jobUrl}/pages/${page}?size=1400`;
                previewDialogMedia.append(image);
            }
            previewEditPagesBtn.hidden = false;
        } else if (['image', 'audio', 'video'].includes(info.kind)) {
            const element = document.createElement(info.kind === 'image' ? 'img' : info.kind);
            if (info.kind === 'image') element.alt = resultName(job);
            else element.controls = true;
            element.addEventListener('error', () => showPreviewNote('Your browser cannot show this file. You can download it.'));
            element.src = `${jobUrl}/file`;
            previewDialogMedia.append(element);
            if (info.kind === 'audio' && summary) showPreviewText(summary); // the chapters of an audiobook
        } else {
            showPreviewNote(info.reason || 'This file cannot be shown here. You can download it.');
            showPreviewText(summary);
            return;
        }
        previewDialogMedia.hidden = false;
        previewDialogMedia.scrollTop = 0;
    }

    // Returns false if the user wants to keep editing.
    function closePreviewModal() {
        if (previewIsChanged() && !confirm('Close without saving your changes?')) return false;
        previewDialog.classList.remove('visible');
        previewDialogMedia.replaceChildren(); // stops playing
        previewDialogEditor.value = previewDialogEditor.defaultValue = '';
        previewedJob = null;
        return true;
    }

    async function savePreviewText() {
        const job = previewedJob, text = previewDialogEditor.value;
        previewSaveBtn.disabled = true;
        previewSaveBtn.textContent = 'Saving…';
        try {
            const response = await authFetch(`/preview/${encodeURIComponent(job.id)}/text`, {
                method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }),
            });
            if (!response.ok) throw new Error(await errorDetail(response, 'The file could not be saved.'));
            if (previewedJob === job) {
                const typed = previewDialogEditor.value;
                previewDialogEditor.defaultValue = text;
                previewDialogEditor.value = typed; // may have changed while it was saved
            }
            requestPoll(0);
            pollForJobUpdates(); // the new size
        } catch (error) {
            if (error.message !== 'Session expired') alert(error.message);
        } finally {
            previewSaveBtn.textContent = 'Save';
            previewSaveBtn.disabled = !previewIsChanged();
        }
    }

    function removeJobRows(jobId) {
        const known = renderedJobs.get(jobId);
        if (known && !known.job.parent_job_id) historyOffset = Math.max(0, historyOffset - 1);
        document.getElementById(`job-${jobId}`)?.remove();
        document.getElementById(`job-${jobId}-details`)?.remove();
        renderedJobs.delete(jobId);
        syncEmptyHistoryRow();
    }

    // --- Uploads ---
    // Returns why the server would refuse this file for the task, or '' if it looks fine.
    function uploadProblem(file, taskType) {
        const extension = getFileExtension(file.name);
        const maxBytes = Number(UPLOAD_LIMITS.max_file_size_bytes) || 0;
        if (maxBytes && file.size > maxBytes) {
            return `File is too large (${formatBytes(file.size)}; the limit is ${formatBytes(maxBytes)}).`;
        }
        const allowed = UPLOAD_LIMITS.allowed_extensions || [];
        if (allowed.length && !allowed.includes(extension)) {
            return `Files of type '${extension || file.name}' are not allowed on this server.`;
        }
        const ocrExtensions = UPLOAD_LIMITS.ocr_extensions || [];
        if (taskType === 'ocr' && ocrExtensions.length && extension !== '.zip' && !ocrExtensions.includes(extension)) {
            return `OCR needs a PDF or an image (${ocrExtensions.join(', ')}).`;
        }
        if (taskType === 'pdf' && !['.pdf', '.zip'].includes(extension)) return 'The PDF tools need PDF files.';
        if (taskType === 'split_text' && ![...TEXT_EXTENSIONS, '.zip'].includes(extension)) return 'Only TXT and MD files can be split.';
        return '';
    }

    function createUploadRow(file, taskType, status) {
        const row = document.createElement('tr');
        row.id = `upload-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
        row.className = 'upload-row';
        const escapedFilename = escapeHtml(file.name);
        const taskLabel = taskLabelHtml({ task_type: taskType });
        row.innerHTML = `
            <td data-label="Select"><span class="cell-value">-</span></td>
            <td data-label="File"><span class="cell-value"><span class="file-cell-content" title="${escapedFilename}">${filenameParts(file.name)}</span></span></td>
            <td data-label="File Size"><span class="cell-value">${fileSizeHtml({ input_filesize: file.size })}</span></td>
            <td data-label="Task"><span class="cell-value">${taskLabel}</span></td>
            <td data-label="Submitted"><span class="cell-value">${escapeHtml(new Date().toLocaleString(USER_LOCALE, DATETIME_FORMAT_OPTIONS))}</span></td>
            <td data-label="Status"><span class="cell-value status-cell-value">${statusBadgeHtml(status)}</span></td>
            <td data-label="Action" class="action-col"><span class="cell-value"><button type="button" class="cancel-button" data-upload-id="${row.id}" title="Cancel upload" aria-label="Cancel upload"><i class="fa">&#xf00d;</i></button></span></td>
        `;
        document.getElementById('jobs-empty-row')?.remove();
        jobListBody.prepend(row);
        return row;
    }

    function showUploadFailure(row, label, message) {
        const statusCell = row.querySelector('.status-cell-value');
        if (statusCell) statusCell.innerHTML = statusBadgeHtml('failed', label, message);
        const actionCell = cellValue(row, 'Action');
        if (actionCell) {
            actionCell.innerHTML = `${errorButtonHtml(message)}<button type="button" class="cancel-button" data-dismiss-upload="${row.id}" title="Remove from list" aria-label="Remove from list"><i class="fa">&#xf00d;</i></button>`;
        }
        const detailsRow = document.createElement('tr');
        detailsRow.id = `${row.id}-details`;
        detailsRow.className = 'job-details-row upload-row';
        detailsRow.innerHTML = `<td colspan="7" class="job-details-content"><div class="job-details-grid">${errorDetailHtml(message)}</div></td>`;
        row.after(detailsRow);
    }

    // Uploads one chunk; network errors, 5xx and 429 are retried with backoff, other errors are final.
    async function uploadChunk(formData, signal) {
        for (let attempt = 1; ; attempt++) {
            let response;
            try {
                response = await authFetch('/upload/chunk', { method: 'POST', body: formData, signal });
            } catch (error) {
                if (signal.aborted || error.message === 'Session expired' || attempt >= CHUNK_ATTEMPTS) throw error;
                await sleep(1000 * 2 ** (attempt - 1));
                continue;
            }
            if (response.ok) return;
            const retryable = response.status >= 500 || response.status === 429;
            if (!retryable || attempt >= CHUNK_ATTEMPTS) {
                throw new Error(await errorDetail(response, `Chunk upload failed (HTTP ${response.status})`));
            }
            await sleep(1000 * 2 ** (attempt - 1));
        }
    }

    // Sends the file and returns the number of chunks.
    async function transferFile(file, uploadId, signal, onProgress) {
        const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
        for (let chunkNumber = 0; chunkNumber < totalChunks; chunkNumber++) {
            const start = chunkNumber * CHUNK_SIZE;
            const formData = new FormData();
            formData.append('chunk', file.slice(start, Math.min(start + CHUNK_SIZE, file.size)), file.name);
            formData.append('upload_id', uploadId);
            formData.append('chunk_number', chunkNumber);
            await uploadChunk(formData, signal);
            onProgress(Math.round(((chunkNumber + 1) / totalChunks) * 100));
        }
        return totalChunks;
    }

    async function finalizeUpload(file, uploadId, totalChunks, taskType, options = {}) {
        const response = await authFetch('/upload/finalize', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ upload_id: uploadId, original_filename: file.name, total_chunks: totalChunks, task_type: taskType, ...options }),
        });
        if (!response.ok) throw new Error(await errorDetail(response, 'Finalization failed'));
        return response.json();
    }

    // For the page editor: stores a PDF on the server without starting a task.
    async function uploadPdf(file, onProgress) {
        const problem = getFileExtension(file.name) === '.pdf' ? uploadProblem(file, 'pdf') : 'This is not a PDF.';
        if (problem) throw new Error(problem);
        const uploadId = `pdf-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
        const totalChunks = await transferFile(file, uploadId, new AbortController().signal, onProgress);
        return finalizeUpload(file, uploadId, totalChunks, 'source');
    }

    // Shows a job that was just created.
    function showNewJob(job) {
        if (jobMatchesFilters(job)) {
            if (!job.parent_job_id && !renderedJobs.has(job.id)) historyOffset++;
            renderJobRow(job);
        }
        syncEmptyHistoryRow();
        handleSelectionChange();
        requestPoll();
    }

    async function uploadFileInChunks(entry) {
        const { file, taskType, options, row, controller } = entry;
        const uploadId = row.id;
        let totalChunks;
        const statusCell = row.querySelector('.status-cell-value');
        statusCell.innerHTML = `${statusBadgeHtml('uploading')}${progressBarHtml(0)}`;
        const progressBar = statusCell.querySelector('.progress-bar');

        try {
            totalChunks = await transferFile(file, uploadId, controller.signal, percent => { progressBar.style.width = `${percent}%`; });
        } catch (error) {
            if (controller.signal.aborted) return;
            console.error(`Error uploading ${file.name}:`, error);
            if (error.message !== 'Session expired') showUploadFailure(row, 'Upload Failed', error.message);
            return;
        }

        // Finalize the upload. Not retried: a repeated finalize can't tell whether the first one created the job.
        if (controller.signal.aborted) return;
        try {
            const job = await finalizeUpload(file, uploadId, totalChunks, taskType, options);
            row.remove();
            showNewJob(job);
        } catch (error) {
            console.error('Error finalizing upload:', error);
            if (error.message !== 'Session expired') showUploadFailure(row, 'Finalization Failed', error.message);
        }
    }

    function pumpUploadQueue() {
        while (activeUploads < MAX_PARALLEL_UPLOADS && uploadQueue.length > 0) {
            const entry = uploadQueue.shift();
            activeUploads++;
            uploadFileInChunks(entry).finally(() => {
                activeUploads--;
                uploadsById.delete(entry.row.id);
                pumpUploadQueue();
            });
        }
    }

    // Checks and queues a file for upload; returns false if it was rejected right away.
    function queueUpload(file, taskType, options) {
        const problem = uploadProblem(file, taskType);
        const row = createUploadRow(file, taskType, problem ? 'failed' : 'queued');
        if (problem) {
            showUploadFailure(row, 'Not Uploaded', problem);
            return false;
        }
        const entry = { file, taskType, options: { ...options }, row, controller: new AbortController() };
        uploadsById.set(row.id, entry);
        uploadQueue.push(entry);
        pumpUploadQueue();
        return true;
    }

    function cancelUpload(uploadId) {
        const entry = uploadsById.get(uploadId);
        if (!entry) return;
        const queuedAt = uploadQueue.indexOf(entry);
        if (queuedAt >= 0) {
            uploadQueue.splice(queuedAt, 1);
            uploadsById.delete(uploadId);
        }
        entry.controller.abort();
        entry.row.remove();
    }

    // Closing the tab would silently drop uploads that are still running.
    window.addEventListener('beforeunload', event => {
        if (activeUploads > 0 || uploadQueue.length > 0) {
            event.preventDefault();
            event.returnValue = '';
        }
    });

    // Output format and skip options; the main form and the drop dialog have the same fields.
    function ttsOptions(prefix) {
        return {
            tts_format: document.getElementById(`${prefix}-tts-format-select`).value,
            skip_characters: document.getElementById(`${prefix}-tts-skip-characters`).value,
            skip_chapters: document.getElementById(`${prefix}-tts-skip-chapters`).value,
            skip_front_matter: document.getElementById(`${prefix}-tts-front-matter-checkbox`).checked,
        };
    }

    // The fields of the PDF tools; the main form and the dialog have the same.
    function pdfAction(prefix) {
        return document.getElementById(`${prefix}-pdf-action`).value;
    }

    function showPdfFields(prefix) {
        const action = pdfAction(prefix);
        document.querySelectorAll(`[data-pdf-field^="${prefix}-"]`).forEach(field => { field.hidden = field.dataset.pdfField !== `${prefix}-${action}`; });
        document.getElementById(prefix === 'main' ? 'start-pdf-btn' : 'dialog-start-pdf').textContent = PDF_BUTTONS[action];
    }

    // Arranging pages needs the finished PDF, so it is left out for a job that is still running.
    function setPdfActions(prefix, withEditor = true) {
        const actions = Object.keys(PDF_ACTIONS).filter(action => withEditor || action !== 'edit');
        pdfActionChoices[prefix].clearStore();
        pdfActionChoices[prefix].setChoices(actions.map((value, index) => ({ value, label: PDF_ACTIONS[value], selected: index === 0 })), 'value', 'label', true);
        showPdfFields(prefix);
    }

    function wholeNumber(id, name) {
        const input = document.getElementById(id);
        if (input.value && input.checkValidity()) return Number(input.value);
        alert(`${name} must be a whole number from ${input.min} to ${input.max}.`);
        return null;
    }

    function pdfOptions(prefix) {
        const action = pdfAction(prefix);
        if (action === 'rotate') return { pdf_rotate: Number(document.getElementById(`${prefix}-pdf-rotate`).value) };
        if (action === 'compress') return { pdf_compress: document.getElementById(`${prefix}-pdf-compress`).value };
        const every = wholeNumber(`${prefix}-pdf-split-every`, 'Pages per file');
        return every && { pdf_split_every: every };
    }

    function splitOptions(prefix) {
        const parts = wholeNumber(`${prefix}-split-parts`, 'The number of files');
        return parts && { split_parts: parts };
    }

    // --- Voice samples ---
    const voicePlayer = new Audio();
    let voiceSampleRequest = 0;
    const sampleButtons = document.querySelectorAll('.voice-sample-button');

    function setSampleState(state, button = null) {
        sampleButtons.forEach(b => {
            const own = b === button ? state : 'idle';
            b.classList.toggle('loading', own === 'loading');
            b.querySelector('.fa').textContent = { idle: '\uf04b', loading: '\uf110', playing: '\uf04d' }[own];
            b.title = { idle: 'Listen to this voice', loading: 'Preparing the sample. A voice used for the first time is downloaded.', playing: 'Stop' }[own];
            b.dataset.state = own;
        });
    }

    function stopVoiceSample() {
        voiceSampleRequest++;
        voicePlayer.pause();
        setSampleState('idle');
    }

    async function playVoiceSample(button) {
        const wasActive = button.dataset.state && button.dataset.state !== 'idle';
        stopVoiceSample();
        if (wasActive) return;
        const choices = button.dataset.voiceSelect === 'main' ? ttsChoices : dialogTtsChoices;
        const voice = choices ? choices.getValue(true) : '';
        if (!voice) return alert('Please select a voice first.');
        const request = voiceSampleRequest;
        const url = `/api/v1/tts-voices/sample?voice=${encodeURIComponent(voice)}`;
        setSampleState('loading', button);
        try {
            for (;;) {
                const response = await authFetch(url);
                if (request !== voiceSampleRequest) return;
                if (response.status === 200) break;
                if (response.status !== 202) throw new Error(await errorDetail(response, 'The sample could not be made.'));
                await sleep(700);
                if (request !== voiceSampleRequest) return;
            }
            voicePlayer.src = apiUrl(url);
            setSampleState('playing', button);
            await voicePlayer.play();
        } catch (error) {
            if (request !== voiceSampleRequest) return;
            setSampleState('idle');
            // Some browsers only play right after a click; the sample is ready for the next one.
            if (error.name === 'NotAllowedError') button.title = 'The sample is ready. Click to play it.';
            else if (error.message !== 'Session expired') alert(error.message);
        }
    }

    async function handleUrlTranscription() {
        const url = urlInput.value.trim();
        if (!url) return;
        urlInput.readOnly = true;
        startUrlTranscriptionBtn.disabled = true;
        try {
            const response = await authFetch('/api/v1/transcribe-url', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    url,
                    model_size: transcriptionChoices.getValue(true),
                    language: whisperLanguageChoices ? whisperLanguageChoices.getValue(true) : (mainWhisperLanguageSelect ? mainWhisperLanguageSelect.value : ''),
                    generate_timestamps: document.getElementById('main-timestamps-checkbox').checked,
                }),
            });
            if (!response.ok) throw new Error(await errorDetail(response, 'The link could not be submitted.'));
            renderJobRow(await response.json());
            showView('history');
            urlInput.value = '';
            handleSelectionChange();
            requestPoll();
        } catch (error) {
            console.error('Error submitting link:', error);
            if (error.message !== 'Session expired') alert(error.message);
        } finally {
            urlInput.readOnly = false;
            startUrlTranscriptionBtn.disabled = !urlInput.value.trim();
        }
    }

    function taskOptionsFromMainForm(taskType) {
        const options = {};
        if (taskType === 'conversion') {
            const selectedFormat = conversionChoices.getValue(true);
            if (!selectedFormat) return alert('Please select a format to convert to.');
            options.output_format = selectedFormat;
        } else if (taskType === 'transcription') {
            options.model_size = transcriptionChoices.getValue(true);
            options.language = whisperLanguageChoices ? whisperLanguageChoices.getValue(true) : (mainWhisperLanguageSelect ? mainWhisperLanguageSelect.value : '');
            options.generate_timestamps = document.getElementById('main-timestamps-checkbox').checked;
            savePrefs({
                whisperModel: options.model_size,
                whisperLanguage: options.language,
                whisperTimestamps: options.generate_timestamps,
            });
        } else if (taskType === 'tts') {
            const selectedModel = ttsChoices.getValue(true);
            if (!selectedModel) return alert('Please select a voice model.');
            options.model_name = selectedModel;
            savePrefs({ ttsVoice: selectedModel });
            Object.assign(options, ttsOptions('main'));
        } else if (taskType === 'ocr') {
            options.ocr_language = selectedOcrLanguage();
            savePrefs({ ocrLanguages: options.ocr_language ? options.ocr_language.split('+') : [] });
        } else if (taskType === 'pdf') {
            return pdfOptions('main');
        } else if (taskType === 'split_text') {
            return splitOptions('main');
        }
        return options;
    }

    function openPdfEditorWith(files) {
        const other = files.find(file => getFileExtension(file.name) !== '.pdf');
        if (other) return alert(`The page editor needs PDF files; "${other.name}" is not one.`);
        pdfEditor.open({ files });
        return true;
    }

    function handleTaskRequest(taskType) {
        if (!selectedFiles.length || toolButtons[taskType].disabled) return;
        if (taskType === 'pdf' && pdfAction('main') === 'edit') {
            if (!openPdfEditorWith(selectedFiles.slice())) return;
        } else {
            const options = taskOptionsFromMainForm(taskType);
            if (!options) return;
            selectedFiles.forEach(file => queueUpload(file, taskType, options));
            showView('history');
        }
        selectedFiles.length = 0;
        refreshQueue();
    }

    function setupDragAndDropListeners() {
        let dragCounter = 0;
        window.addEventListener('dragenter', e => {
            if (!e.dataTransfer.types.includes('Files')) return;
            e.preventDefault();
            dragCounter++;
            document.body.classList.toggle('dragging', !dropZone.contains(e.target));
            dropZone.classList.toggle('drag-over', dropZone.contains(e.target));
        });
        function clearDrag() {
            dragCounter = 0;
            document.body.classList.remove('dragging');
            dropZone.classList.remove('drag-over');
        }
        window.addEventListener('dragleave', () => { if (--dragCounter <= 0) clearDrag(); });
        window.addEventListener('dragover', e => e.preventDefault());
        window.addEventListener('drop', e => {
            e.preventDefault();
            clearDrag();
            if (!e.dataTransfer.files.length) return;
            if (dropZone.contains(e.target)) {
                addFiles(e.dataTransfer.files);
            } else {
                stagedFiles = Array.from(e.dataTransfer.files);
                showActionDialog();
            }
        });
    }

    // --- Output formats ---
    function toolFormatGroup(toolKey, tool) {
        return {
            label: tool.name,
            choices: Object.keys(tool.formats || {}).map(formatKey => ({
                value: `${toolKey}_${formatKey}`,
                label: `${tool.name} - ${tool.formats[formatKey]}`
            }))
        };
    }

    // ZIP contents are checked by the server, so archives do not restrict the format list.
    function inputTypes(files) {
        return [...new Set(files.map(file => getFileExtension(file.name)))].filter(ext => ext !== '.zip');
    }

    function conversionToolsFor(types) {
        return Object.entries(window.APP_CONFIG.conversionTools || {}).filter(([, tool]) =>
            Object.keys(tool.formats || {}).length && types.every(ext => tool.supported_input?.includes(ext)));
    }

    function setFormatChoices(choices, files) {
        const types = inputTypes(files);
        const groups = conversionToolsFor(types).map(([key, tool]) => toolFormatGroup(key, tool));
        if (!groups.length) {
            const label = files.length === 1 ? `No conversion available for ${types[0] || 'this file type'}` : 'No output format supports all selected files';
            groups.push({ value: '', label, disabled: true });
        }
        choices.clearStore();
        choices.setChoices(groups, 'value', 'label', true);
    }

    function showDialogView(viewName) {
        dialogInitialView.style.display = viewName === 'initial' ? 'grid' : 'none';
        dialogConvertView.style.display = viewName === 'convert' ? 'block' : 'none';
        if (dialogOcrView) dialogOcrView.style.display = viewName === 'ocr' ? 'block' : 'none';
        if (dialogTranscribeView) dialogTranscribeView.style.display = viewName === 'transcribe' ? 'block' : 'none';
        dialogTtsView.style.display = viewName === 'tts' ? 'block' : 'none';
        dialogPdfView.style.display = viewName === 'pdf' ? 'block' : 'none';
        dialogSplitView.style.display = viewName === 'split' ? 'block' : 'none';
        if (viewName !== 'tts') stopVoiceSample();
    }

    // Every file needs to work with the same tool. ZIP contents are checked by the server.
    function compatibleTasks(files) {
        const types = inputTypes(files);
        const tasks = [];
        if (conversionToolsFor(types).length) tasks.push('conversion');
        if (types.every(ext => UPLOAD_LIMITS.ocr_extensions?.includes(ext))) tasks.push('ocr');
        if (types.every(ext => MEDIA_EXTENSION_RE.test(ext))) tasks.push('transcription');
        if (types.every(ext => UPLOAD_LIMITS.tts_extensions?.includes(ext))) tasks.push('tts');
        if (types.every(ext => ext === '.pdf')) tasks.push('pdf');
        if (types.every(ext => TEXT_EXTENSIONS.includes(ext))) tasks.push('split_text');
        return tasks;
    }

    function continuationTasks(job) {
        const name = resultName(job);
        return getFileExtension(name) ? compatibleTasks([{ name }]) : [];
    }

    function showContinueDialog(jobId) {
        const entry = renderedJobs.get(jobId);
        if (!entry) return;
        stagedJob = entry.job;
        stagedFiles = [{ name: resultName(entry.job) }];
        showActionDialog();
    }

    async function queueNextStep(job, taskType, options) {
        try {
            const response = await authFetch(`/api/v1/jobs/${encodeURIComponent(job.id)}/next`, {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ task_type: taskType, ...options }),
            });
            if (!response.ok) throw new Error(await errorDetail(response, 'The task could not be added.'));
            showNewJob(await response.json());
        } catch (error) {
            if (error.message !== 'Session expired') alert(error.message);
        }
    }

    function showActionDialog() {
        const tasks = compatibleTasks(stagedFiles);
        if (!stagedJob && (!tasks.length || stagedFiles.some(file => uploadProblem(file)))) {
            addFiles(stagedFiles);
            stagedFiles = null;
            return;
        }
        dialogTitle.textContent = stagedJob ? 'Continue With the Result' : 'Choose Action';
        if (!stagedJob) {
            dialogDescription.textContent = `${stagedFiles.length} file${stagedFiles.length === 1 ? '' : 's'} dropped. What would you like to do?`;
        } else {
            const name = stagedFiles[0].name;
            dialogDescription.textContent = stagedJob.status === 'completed' ? `What should happen with ${name}?` : `What should happen with ${name} when it is ready?`;
        }
        const buttons = { conversion: dialogConvertBtn, ocr: dialogOcrBtn, transcription: dialogTranscribeBtn, tts: dialogTtsBtn, pdf: dialogPdfBtn, split_text: dialogSplitBtn };
        Object.entries(buttons).forEach(([task, button]) => { button.hidden = !tasks.includes(task); });
        // The editor works on finished PDFs, not on the files in a ZIP.
        setPdfActions('dialog', stagedFiles.every(file => getFileExtension(file.name) === '.pdf') && (!stagedJob || stagedJob.status === 'completed'));

        if (dialogConversionChoices) dialogConversionChoices.destroy();
        dialogConversionChoices = new Choices(dialogOutputFormatSelect, { searchEnabled: true, itemSelectText: 'Select', shouldSort: false, placeholder: true, placeholderValue: 'Select a format...' });
        setFormatChoices(dialogConversionChoices, stagedFiles);

        if (dialogOcrLanguageSelect) {
            if (dialogOcrLanguageChoices) dialogOcrLanguageChoices.destroy();
            dialogOcrLanguageChoices = new Choices(dialogOcrLanguageSelect, { removeItemButton: true, searchEnabled: true, itemSelectText: '', shouldSort: true, placeholder: true, placeholderValue: 'Server default' });
            const currentOcr = selectedOcrLanguage().split('+').filter(Boolean);
            const activeOcr = currentOcr.length > 0 ? currentOcr : ocrDefaultLanguages;
            dialogOcrLanguageChoices.setChoices(
                ocrLanguagesCache.map(lang => ({ value: lang, label: lang, selected: activeOcr.includes(lang) })),
                'value', 'label', true
            );
        }

        if (dialogModelSizeSelect) {
            if (dialogModelSizeChoices) dialogModelSizeChoices.destroy();
            const currentModel = transcriptionChoices ? transcriptionChoices.getValue(true) : mainModelSizeSelect.value;
            if (currentModel) dialogModelSizeSelect.value = currentModel;
            dialogModelSizeChoices = new Choices(dialogModelSizeSelect, { searchEnabled: false, shouldSort: false, itemSelectText: '' });
            if (currentModel) dialogModelSizeChoices.setChoiceByValue(currentModel);
        }

        if (dialogWhisperLanguageSelect) {
            if (dialogWhisperLanguageChoices) dialogWhisperLanguageChoices.destroy();
            const currentLang = whisperLanguageChoices ? whisperLanguageChoices.getValue(true) : (mainWhisperLanguageSelect ? mainWhisperLanguageSelect.value : '');
            dialogWhisperLanguageSelect.value = currentLang || '';
            dialogWhisperLanguageChoices = new Choices(dialogWhisperLanguageSelect, { searchEnabled: true, shouldSort: false, itemSelectText: '' });
            dialogWhisperLanguageChoices.setChoiceByValue(currentLang || '');
        }

        const mainTs = document.getElementById('main-timestamps-checkbox');
        const dialogTs = document.getElementById('dialog-timestamps-checkbox');
        if (mainTs && dialogTs) dialogTs.checked = mainTs.checked;

        if (dialogTtsChoices) dialogTtsChoices.destroy();
        dialogTtsChoices = new Choices(dialogTtsModelSelect, { searchEnabled: true, itemSelectText: 'Select', shouldSort: false, placeholder: true, placeholderValue: 'Select a voice...' });
        dialogTtsChoices.setChoices(ttsModelsCache, 'value', 'label', true);
        const currentVoice = ttsChoices ? ttsChoices.getValue(true) : '';
        if (currentVoice) dialogTtsChoices.setChoiceByValue(currentVoice);

        showDialogView('initial');
        actionDialog.classList.add('visible');
    }

    function closeActionDialog() {
        actionDialog.classList.remove('visible');
        stopVoiceSample();
        stagedFiles = null;
        stagedJob = null;
        if (dialogConversionChoices) { dialogConversionChoices.destroy(); dialogConversionChoices = null; }
        if (dialogOcrLanguageChoices) { dialogOcrLanguageChoices.destroy(); dialogOcrLanguageChoices = null; }
        if (dialogModelSizeChoices) { dialogModelSizeChoices.destroy(); dialogModelSizeChoices = null; }
        if (dialogWhisperLanguageChoices) { dialogWhisperLanguageChoices.destroy(); dialogWhisperLanguageChoices = null; }
        if (dialogTtsChoices) { dialogTtsChoices.destroy(); dialogTtsChoices = null; }
    }

    function handleDialogAction(action) {
        if (!stagedFiles) return;
        let options = {};
        if (action === 'conversion') {
            const selectedFormat = dialogConversionChoices.getValue(true);
            if (!selectedFormat) return alert('Please select a format to convert to.');
            options.output_format = selectedFormat;
        } else if (action === 'transcription') {
            options.model_size = dialogModelSizeChoices ? dialogModelSizeChoices.getValue(true) : (transcriptionChoices ? transcriptionChoices.getValue(true) : mainModelSizeSelect.value);
            options.language = dialogWhisperLanguageChoices ? dialogWhisperLanguageChoices.getValue(true) : '';
            options.generate_timestamps = document.getElementById('dialog-timestamps-checkbox').checked;
        } else if (action === 'tts') {
            const selectedModel = dialogTtsChoices.getValue(true);
            if (!selectedModel) return alert('Please select a voice model.');
            options.model_name = selectedModel;
            Object.assign(options, ttsOptions('dialog'));
        } else if (action === 'ocr') {
            options.ocr_language = selectedOcrLanguageFrom(dialogOcrLanguageChoices) || selectedOcrLanguage();
        } else if (action === 'pdf') {
            if (pdfAction('dialog') === 'edit') {
                if (stagedJob) pdfEditor.open({ jobs: [{ ...stagedJob, original_filename: stagedFiles[0].name }] });
                else if (!openPdfEditorWith(stagedFiles)) return;
                closeActionDialog();
                return;
            }
            options = pdfOptions('dialog');
        } else if (action === 'split_text') {
            options = splitOptions('dialog');
        }
        if (!options) return;
        if (stagedJob) queueNextStep(stagedJob, action, options);
        else {
            stagedFiles.forEach(file => queueUpload(file, action, options));
            showView('history');
        }
        closeActionDialog();
    }

    // "eng+spa" style Tesseract spec from a language picker ("" = server default).
    function selectedOcrLanguageFrom(choicesInstance) {
        const values = choicesInstance ? choicesInstance.getValue(true) : [];
        return (Array.isArray(values) ? values : [values]).filter(Boolean).join('+');
    }

    function selectedOcrLanguage() {
        return selectedOcrLanguageFrom(ocrLanguageChoices);
    }

    async function loadOcrLanguages() {
        try {
            const data = await authFetch('/api/v1/ocr-languages').then(res => res.json());
            const defaults = String(data.default || 'eng').split('+').filter(Boolean);
            ocrLanguagesCache = data.languages || [];
            ocrDefaultLanguages = defaults;
            const saved = loadPrefs().ocrLanguages;
            const validSaved = Array.isArray(saved) ? saved.filter(l => ocrLanguagesCache.includes(l)) : [];
            const selected = validSaved.length > 0 ? validSaved : defaults;
            const choices = ocrLanguagesCache.map(lang => ({ value: lang, label: lang, selected: selected.includes(lang) }));
            if (ocrLanguageChoices) ocrLanguageChoices.setChoices(choices, 'value', 'label', true);
        } catch (error) {
            console.error("Couldn't load OCR languages:", error);
        }
    }

    function setTtsPlaceholder(label) {
        ttsModelsCache = [{ value: '', label, disabled: true }];
        if (ttsChoices) ttsChoices.setChoices(ttsModelsCache, 'value', 'label', true);
    }

    async function loadTtsModels() {
        try {
            const response = await authFetch('/api/v1/tts-voices');
            if (response.status === 501) return setTtsPlaceholder('Text-to-speech is not available on this server');
            if (!response.ok) throw new Error(await errorDetail(response));
            const voicesData = await response.json();
            const voicesArray = [];
            if (Array.isArray(voicesData)) {
                voicesData.forEach(v => {
                    const id = v.id || v.voice_id || v.name;
                    if (id) voicesArray.push({ id, name: v.name || id, lang: (v.language && v.language.name) || v.locale || id.split(/[_-]/)[0] });
                });
            }
            if (voicesArray.length === 0) return setTtsPlaceholder('No voices found');
            const groups = voicesArray.reduce((acc, v) => {
                const langLabel = v.lang || 'Unknown';
                if (!acc[langLabel]) acc[langLabel] = { label: langLabel, choices: [] };
                acc[langLabel].choices.push({ value: v.id, label: v.name });
                return acc;
            }, {});
            ttsModelsCache = Object.values(groups).sort((a, b) => a.label.localeCompare(b.label));
            if (ttsChoices) {
                ttsChoices.setChoices(ttsModelsCache, 'value', 'label', true);
                const savedVoice = loadPrefs().ttsVoice;
                if (savedVoice && voicesArray.some(v => v.id === savedVoice)) {
                    ttsChoices.setChoiceByValue(savedVoice);
                }
            }
        } catch (error) {
            console.error("Couldn't load TTS voices:", error);
            if (error.message !== 'Session expired') setTtsPlaceholder('Error loading voices');
        } finally {
            updateTools();
        }
    }

    function initializeSelectors() {
        const prefs = loadPrefs();
        conversionChoices = new Choices(mainOutputFormatSelect, { searchEnabled: true, itemSelectText: 'Select', shouldSort: false, placeholder: true, placeholderValue: 'Select a format...' });

        if (prefs.whisperModel && Array.from(mainModelSizeSelect.options).some(o => o.value === prefs.whisperModel)) {
            mainModelSizeSelect.value = prefs.whisperModel;
        }
        transcriptionChoices = new Choices(mainModelSizeSelect, { searchEnabled: false, shouldSort: false, itemSelectText: '' });
        if (prefs.whisperModel && Array.from(mainModelSizeSelect.options).some(o => o.value === prefs.whisperModel)) {
            transcriptionChoices.setChoiceByValue(prefs.whisperModel);
        }

        if (mainWhisperLanguageSelect) {
            const savedLang = typeof prefs.whisperLanguage === 'string' ? prefs.whisperLanguage : '';
            if (Array.from(mainWhisperLanguageSelect.options).some(o => o.value === savedLang)) {
                mainWhisperLanguageSelect.value = savedLang;
            }
            whisperLanguageChoices = new Choices(mainWhisperLanguageSelect, { searchEnabled: true, shouldSort: false, itemSelectText: '' });
            if (Array.from(mainWhisperLanguageSelect.options).some(o => o.value === savedLang)) {
                whisperLanguageChoices.setChoiceByValue(savedLang);
            }
        }

        const mainTsCheckbox = document.getElementById('main-timestamps-checkbox');
        if (mainTsCheckbox && typeof prefs.whisperTimestamps === 'boolean') {
            mainTsCheckbox.checked = prefs.whisperTimestamps;
        }

        ttsChoices = new Choices(mainTtsModelSelect, { searchEnabled: true, itemSelectText: 'Select', shouldSort: false, placeholder: true, placeholderValue: 'Select voice...' });
        loadTtsModels();
        for (const prefix of ['main', 'dialog']) {
            // The select keeps its value, so ttsOptions() reads it as before.
            new Choices(document.getElementById(`${prefix}-tts-format-select`), { searchEnabled: false, shouldSort: false, itemSelectText: '' });
        }

        for (const prefix of ['main', 'dialog']) {
            const options = { searchEnabled: false, shouldSort: false, itemSelectText: '' };
            pdfActionChoices[prefix] = new Choices(document.getElementById(`${prefix}-pdf-action`), options);
            new Choices(document.getElementById(`${prefix}-pdf-rotate`), options);
            new Choices(document.getElementById(`${prefix}-pdf-compress`), options);
            setPdfActions(prefix);
            document.getElementById(`${prefix}-pdf-action`).addEventListener('change', () => showPdfFields(prefix));
        }
        pdfEditor = window.createPdfEditor({ authFetch, apiUrl, errorDetail, uploadPdf, onCreated: job => { showNewJob(job); showView('history'); } });

        if (mainOcrLanguageSelect) {
            ocrLanguageChoices = new Choices(mainOcrLanguageSelect, { removeItemButton: true, searchEnabled: true, itemSelectText: '', shouldSort: true, placeholder: true, placeholderValue: 'Server default' });
            loadOcrLanguages();
        }
    }

    function showView(view) {
        workspace.dataset.view = view;
        viewButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.view === view)));
        closeRowMenu();
        if (window.matchMedia('(max-width: 992px)').matches) window.scrollTo(0, 0);
    }

    function selectTool(id) {
        toolTabs.forEach(tab => {
            const card = document.getElementById(tab.getAttribute('aria-controls'));
            tab.setAttribute('aria-pressed', String(card.id === id));
            card.classList.toggle('is-current', card.id === id);
        });
    }

    function addFiles(files) {
        if (!files.length) return;
        selectedFiles.push(...files);
        showView('tools');
        refreshQueue();
    }

    function refreshQueue() {
        fileQueue.replaceChildren();
        selectedFiles.forEach((file, index) => {
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.className = 'file-chip';
            chip.title = file.name;
            chip.setAttribute('aria-label', 'Remove ' + file.name);
            chip.innerHTML = `<span class="file-cell-content">${filenameParts(file.name)}</span><span aria-hidden="true">×</span>`;
            chip.addEventListener('click', () => {
                selectedFiles.splice(index, 1);
                refreshQueue();
                (fileQueue.children[index] || fileQueue.lastElementChild || mainFileInput).focus();
            });
            fileQueue.append(chip);
        });
        setFormatChoices(conversionChoices, selectedFiles);
        const allowEditor = !selectedFiles.some(file => getFileExtension(file.name) === '.zip');
        const editorListed = Boolean(document.querySelector('#main-pdf-action option[value="edit"]'));
        if (allowEditor !== editorListed) setPdfActions('main', allowEditor);
        updateTools(true);
    }

    function updateTools(queueChanged = false) {
        const loaded = selectedFiles.length > 0;
        const invalid = selectedFiles.find(file => uploadProblem(file));
        const hasVoices = ttsModelsCache.some(group => group.choices?.length);
        const tasks = invalid || !loaded ? [] : compatibleTasks(selectedFiles).filter(task => task !== 'tts' || hasVoices);
        document.getElementById('file-warning').textContent = invalid ? `${invalid.name} — ${uploadProblem(invalid)}` :
            (loaded && !tasks.length ? 'No tool supports this selection. Remove a file or choose another type.' : '');
        for (const [task, button] of Object.entries(toolButtons)) {
            const card = button.closest('fieldset');
            const compatible = tasks.includes(task);
            button.disabled = !loaded || !compatible;
            card.classList.toggle('incompatible', loaded && !compatible);
            document.querySelector(`.tool-tabs [aria-controls="${card.id}"]`).classList.toggle('incompatible', loaded && !compatible);
        }
        if (queueChanged && tasks.length && document.querySelector('.is-current.incompatible')) {
            selectTool('tool-' + tasks[0]);
        }
    }

    async function updateFormatCounts() {
        try {
            const response = await authFetch('/api/formats/count');
            if (!response.ok) {
                console.error('Failed to fetch format counts');
                return;
            }
            const data = await response.json();
            const inputCountEl = document.getElementById('input-format-count');
            const outputCountEl = document.getElementById('output-format-count');
            const counterEl = document.getElementById('format-counter');

            if (inputCountEl && outputCountEl && counterEl) {
                inputCountEl.textContent = data.input_formats_count;
                outputCountEl.textContent = data.output_formats_count;
                counterEl.style.display = 'flex';
            }
        } catch (error) {
            console.error('Error fetching format counts:', error);
        }
    }

    // --- Job actions ---
    async function handleCancelJob(jobId) {
        if (!confirm('Are you sure you want to cancel this job?')) return;
        try {
            const response = await authFetch(`/job/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
            if (!response.ok) throw new Error(await errorDetail(response, 'Failed to cancel job.'));
            const result = await response.json();
            if (result.job) renderJobRow(result.job); // shows "cancelled" right away
            handleSelectionChange();
            requestPoll();
        } catch (error) {
            if (error.message !== 'Session expired') alert(`Error: ${error.message}`);
        }
    }

    let zipPreparing = false;

    // The buttons for selected jobs are only there while something is selected.
    function handleSelectionChange() {
        const checkboxes = jobListBody.querySelectorAll('.job-checkbox');
        const selectedCheckboxes = jobListBody.querySelectorAll('.job-checkbox:checked');
        const downloadable = jobListBody.querySelectorAll('.job-checkbox[data-downloadable]:checked').length;
        historyActions.hidden = selectedCheckboxes.length === 0;
        historyActions.parentElement.classList.toggle('has-selection', selectedCheckboxes.length > 0);
        deleteSelectedBtn.disabled = false;
        deleteSelectedBtn.textContent = `Delete (${selectedCheckboxes.length})`;
        downloadSelectedBtn.hidden = downloadable === 0;
        downloadSelectedBtn.disabled = zipPreparing;
        downloadSelectedBtn.textContent = zipPreparing ? 'Preparing ZIP…' : `Download ZIP (${downloadable})`;
        selectAllJobsCheckbox.checked = checkboxes.length > 0 && selectedCheckboxes.length === checkboxes.length;
        selectAllJobsCheckbox.indeterminate = selectedCheckboxes.length > 0 && !selectAllJobsCheckbox.checked;
    }

    async function handleBatchDelete() {
        const selectedIds = Array.from(jobListBody.querySelectorAll('.job-checkbox:checked')).map(cb => cb.value);
        if (selectedIds.length === 0) return;
        if (!confirm(`Delete ${selectedIds.length} job(s) and their files? ZIP batches are deleted with all their files.`)) return;
        deleteSelectedBtn.disabled = true;
        try {
            const response = await authFetch('/jobs/delete', {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ job_ids: selectedIds })
            });
            if (!response.ok) throw new Error('Delete failed.');
            const result = await response.json();
            (result.deleted || []).forEach(removeJobRows);
        } catch (error) {
            console.error("Batch delete error:", error);
            if (error.message !== 'Session expired') alert("Could not delete the selected jobs. Please try again.");
        } finally {
            selectAllJobsCheckbox.checked = false;
            handleSelectionChange();
        }
    }

    // The ZIP is requested with a form post into a hidden frame, so the browser streams it straight
    // to disk with its own progress display (fetch + blob held the whole archive in memory first).
    function downloadFrame() {
        let frame = document.getElementById('download-frame');
        if (frame) return frame;
        frame = document.createElement('iframe');
        frame.id = 'download-frame';
        frame.name = 'download-frame';
        frame.hidden = true;
        document.body.appendChild(frame);
        // Downloads don't load anything into the frame; an error response does.
        frame.addEventListener('load', () => {
            let text = '';
            try { text = (frame.contentDocument && frame.contentDocument.body && frame.contentDocument.body.textContent) || ''; } catch (e) { /* not readable */ }
            if (!text.trim()) return;
            let message = text.trim();
            try { message = JSON.parse(message).detail || message; } catch (e) { /* plain text */ }
            alert(`Could not download files: ${message}`);
        });
        return frame;
    }

    function handleBatchDownload() {
        const selectedIds = Array.from(jobListBody.querySelectorAll('.job-checkbox[data-downloadable]:checked')).map(cb => cb.value);
        if (selectedIds.length === 0) return;
        const form = document.createElement('form');
        form.method = 'POST';
        form.action = apiUrl('/download/batch');
        form.target = downloadFrame().name;
        form.hidden = true;
        selectedIds.forEach(id => {
            const input = document.createElement('input');
            input.type = 'hidden';
            input.name = 'job_ids';
            input.value = id;
            form.appendChild(input);
        });
        document.body.appendChild(form);
        form.submit();
        form.remove();
        zipPreparing = true;
        handleSelectionChange();
        setTimeout(() => {
            zipPreparing = false;
            handleSelectionChange();
        }, 2000);
    }

    async function loadInitialJobs(attempt = 1) {
        try {
            historyOffset = 0;
            const response = await authFetch(buildJobsUrl({ offset: 0, limit: HISTORY_PAGE_SIZE }));
            if (!response.ok) throw new Error('Failed to fetch jobs.');
            const jobs = await response.json();
            historyHasMore = response.headers.get('X-Has-More') === 'true';
            historyOffset = jobs.filter(j => !j.parent_job_id).length;
            jobListBody.querySelectorAll('tr:not(.upload-row)').forEach(row => row.remove());
            renderedJobs.clear();
            pollErrors = 0;
            renderJobs(jobs);
            updatePaginationControls();
            handleSelectionChange();
            requestPoll();
        } catch (error) {
            console.error("Couldn't load job history:", error);
            if (error.message === 'Session expired') return;
            pollErrors = Math.max(pollErrors, 1);
            updateConnectionStatus();
            if (!document.getElementById('jobs-load-error')) {
                jobListBody.insertAdjacentHTML('beforeend', '<tr id="jobs-load-error"><td colspan="7" style="text-align: center;">Could not load job history. Retrying…</td></tr>');
            }
            setTimeout(() => loadInitialJobs(attempt + 1), Math.min(POLL_ERROR_MAX_MS, 2000 * attempt));
        }
    }

    async function loadMoreJobs() {
        if (historyLoadingMore || !historyHasMore) return;
        historyLoadingMore = true;
        updatePaginationControls();
        try {
            const response = await authFetch(buildJobsUrl({ offset: historyOffset, limit: HISTORY_PAGE_SIZE }));
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const jobs = await response.json();
            historyHasMore = response.headers.get('X-Has-More') === 'true';
            historyOffset += jobs.filter(j => !j.parent_job_id).length;
            renderJobs(jobs, { append: true });
            handleSelectionChange();
        } catch (error) {
            console.error("Couldn't load more jobs:", error);
            if (error.message !== 'Session expired') alert('Could not load older jobs. Please try again.');
        } finally {
            historyLoadingMore = false;
            updatePaginationControls();
        }
    }

    function applyHistoryFilters() {
        historyFilters = {
            q: (historySearchInput?.value || '').trim(),
            status: historyStatusFilter?.value || '',
            task_type: historyTaskFilter?.value || '',
        };
        loadInitialJobs();
    }

    function toggleSubJobs(parentRow) {
        parentRow.classList.toggle('sub-jobs-visible');
        const visible = parentRow.classList.contains('sub-jobs-visible');
        const parentId = parentRow.id.replace('job-', '');
        jobListBody.querySelectorAll('tr').forEach(row => {
            if (row.dataset.parentId !== parentId) return;
            if (row.classList.contains('sub-job')) {
                row.classList.toggle('is-visible', visible);
                if (!visible) toggleDetails(row, false); // a sub-job's open details row closes with it
            }
        });
        parentRow.querySelector('.file-name-button')?.setAttribute('aria-expanded', String(visible));
    }

    function initializeApp() {
        // Check if required elements exist
        const requiredElements = [
            'app-container', 'main-file-input', 'job-list-body',
            'start-conversion-btn', 'start-ocr-btn', 'start-transcription-btn', 'start-tts-btn'
        ];

        for (const id of requiredElements) {
            const element = document.getElementById(id);
            if (!element) {
                console.error(`Required element with ID "${id}" not found`);
                return;
            }
        }

        if (appContainer) appContainer.style.display = 'block';
        if (loginContainer) loginContainer.style.display = 'none';

        // Setup event listeners
        for (const [task, button] of Object.entries(toolButtons)) {
            button.addEventListener('click', () => handleTaskRequest(task));
        }
        viewButtons.forEach(button => button.addEventListener('click', () => showView(button.dataset.view)));
        toolTabs.forEach(tab => tab.addEventListener('click', () => selectTool(tab.getAttribute('aria-controls'))));
        sampleButtons.forEach(button => button.addEventListener('click', () => playVoiceSample(button)));
        voicePlayer.addEventListener('ended', () => setSampleState('idle'));
        if (startUrlTranscriptionBtn) {
            startUrlTranscriptionBtn.addEventListener('click', handleUrlTranscription);
            urlInput.addEventListener('input', () => {
                startUrlTranscriptionBtn.disabled = !urlInput.value.trim();
            });
            urlInput.addEventListener('keydown', e => {
                if (e.key === 'Enter') { e.preventDefault(); startUrlTranscriptionBtn.click(); }
            });
        }
        mainFileInput.addEventListener('change', () => {
            addFiles(mainFileInput.files);
            mainFileInput.value = '';
        });
        downloadSelectedBtn.addEventListener('click', handleBatchDownload);
        deleteSelectedBtn.addEventListener('click', handleBatchDelete);
        selectAllJobsCheckbox.addEventListener('change', () => {
            const checkboxes = jobListBody.querySelectorAll('.job-checkbox');
            checkboxes.forEach(checkbox => {
                checkbox.checked = selectAllJobsCheckbox.checked;
            });
            handleSelectionChange();
        });
        jobListBody.addEventListener('change', e => e.target.classList.contains('job-checkbox') && handleSelectionChange());
        jobListBody.addEventListener('click', e => {
            const button = e.target.closest('button');
            if (button && button.dataset.continueJobId) {
                e.preventDefault();
                showContinueDialog(button.dataset.continueJobId);
                return;
            }
            if (button && button.classList.contains('preview-button')) {
                e.preventDefault();
                if (button.dataset.previewJobId) openPreviewModal(button.dataset.previewJobId);
                return;
            }

            if (button && button.classList.contains('cancel-button')) {
                e.preventDefault();
                if (button.dataset.jobId) handleCancelJob(button.dataset.jobId);
                else if (button.dataset.uploadId) cancelUpload(button.dataset.uploadId);
                else if (button.dataset.dismissUpload) {
                    document.getElementById(`${button.dataset.dismissUpload}-details`)?.remove();
                    document.getElementById(button.dataset.dismissUpload)?.remove();
                }
                return;
            }

            if (button && button.classList.contains('menu-button')) {
                if (rowMenuJobId === button.dataset.menuJobId) closeRowMenu();
                else openRowMenu(button);
                return;
            }

            const row = e.target.closest('tr');
            if (button && (button.classList.contains('error-button') || !row.classList.contains('parent-job'))) {
                toggleDetails(row);
                return;
            }

            if (row && row.classList.contains('parent-job') && !e.target.closest('a, label')) toggleSubJobs(row);
        });

        rowMenu.addEventListener('click', handleRowMenuClick);
        rowMenu.addEventListener('keydown', handleRowMenuKey);
        document.addEventListener('pointerdown', e => {
            if (!e.target.closest('.row-menu, .menu-button')) closeRowMenu();
        });
        window.addEventListener('scroll', () => closeRowMenu(), { capture: true, passive: true });
        window.addEventListener('resize', () => closeRowMenu());

        // Dialog listeners
        dialogConvertBtn.addEventListener('click', () => showDialogView('convert'));
        dialogOcrBtn.addEventListener('click', () => showDialogView('ocr'));
        dialogTranscribeBtn.addEventListener('click', () => showDialogView('transcribe'));
        dialogTtsBtn.addEventListener('click', () => showDialogView('tts'));
        dialogPdfBtn.addEventListener('click', () => showDialogView('pdf'));
        dialogSplitBtn.addEventListener('click', () => showDialogView('split'));
        document.getElementById('dialog-back-pdf').addEventListener('click', () => showDialogView('initial'));
        document.getElementById('dialog-back-split').addEventListener('click', () => showDialogView('initial'));
        document.getElementById('dialog-start-pdf').addEventListener('click', () => handleDialogAction('pdf'));
        document.getElementById('dialog-start-split').addEventListener('click', () => handleDialogAction('split_text'));
        dialogBackBtn.addEventListener('click', () => showDialogView('initial'));
        if (dialogBackOcrBtn) dialogBackOcrBtn.addEventListener('click', () => showDialogView('initial'));
        if (dialogBackTranscribeBtn) dialogBackTranscribeBtn.addEventListener('click', () => showDialogView('initial'));
        dialogBackTtsBtn.addEventListener('click', () => showDialogView('initial'));
        dialogStartConversionBtn.addEventListener('click', () => handleDialogAction('conversion'));
        if (dialogStartOcrBtn) dialogStartOcrBtn.addEventListener('click', () => handleDialogAction('ocr'));
        if (dialogStartTranscriptionBtn) dialogStartTranscriptionBtn.addEventListener('click', () => handleDialogAction('transcription'));
        dialogStartTtsBtn.addEventListener('click', () => handleDialogAction('tts'));
        dialogCancelBtn.addEventListener('click', closeActionDialog);
        if (previewCloseBtn) previewCloseBtn.addEventListener('click', closePreviewModal);
        if (previewDialog) {
            previewDialog.addEventListener('click', e => {
                if (e.target === previewDialog) closePreviewModal();
            });
        }
        previewSaveBtn.addEventListener('click', savePreviewText);
        previewDialogEditor.addEventListener('input', () => { previewSaveBtn.disabled = !previewIsChanged(); });
        previewEditPagesBtn.addEventListener('click', () => {
            const job = previewedJob;
            if (closePreviewModal()) pdfEditor.open({ jobs: [{ ...job, original_filename: resultName(job) }] });
        });
        if (previewCopyBtn && previewDialogContent) {
            previewCopyBtn.addEventListener('click', async () => {
                const text = previewDialogEditor.hidden ? previewDialogContent.textContent : previewDialogEditor.value;
                if (!text) return;
                try {
                    await navigator.clipboard.writeText(text);
                    previewCopyBtn.textContent = 'Copied!';
                    setTimeout(() => { previewCopyBtn.textContent = 'Copy'; }, 2000);
                } catch (e) {
                    if (!previewDialogEditor.hidden) return previewDialogEditor.select();
                    const sel = window.getSelection();
                    const range = document.createRange();
                    range.selectNodeContents(previewDialogContent);
                    sel.removeAllRanges();
                    sel.addRange(range);
                    previewCopyBtn.textContent = 'Selected';
                    setTimeout(() => { previewCopyBtn.textContent = 'Copy'; }, 2000);
                }
            });
        }
        if (historySearchInput) {
            historySearchInput.addEventListener('input', () => {
                clearTimeout(filterDebounceTimer);
                filterDebounceTimer = setTimeout(applyHistoryFilters, 250);
            });
        }
        if (historyStatusFilter) historyStatusFilter.addEventListener('change', applyHistoryFilters);
        if (historyTaskFilter) historyTaskFilter.addEventListener('change', applyHistoryFilters);
        if (loadMoreJobsBtn) loadMoreJobsBtn.addEventListener('click', loadMoreJobs);

        // Save user preferences as options change
        mainModelSizeSelect.addEventListener('change', () => savePrefs({ whisperModel: mainModelSizeSelect.value }));
        if (mainWhisperLanguageSelect) {
            mainWhisperLanguageSelect.addEventListener('change', () => savePrefs({ whisperLanguage: mainWhisperLanguageSelect.value }));
        }
        const mainTsCheckbox = document.getElementById('main-timestamps-checkbox');
        if (mainTsCheckbox) {
            mainTsCheckbox.addEventListener('change', () => savePrefs({ whisperTimestamps: mainTsCheckbox.checked }));
        }
        if (mainOcrLanguageSelect) {
            mainOcrLanguageSelect.addEventListener('change', () => {
                const spec = selectedOcrLanguage();
                savePrefs({ ocrLanguages: spec ? spec.split('+') : [] });
            });
        }
        mainTtsModelSelect.addEventListener('change', () => {
            const voice = ttsChoices ? ttsChoices.getValue(true) : mainTtsModelSelect.value;
            if (voice) savePrefs({ ttsVoice: voice });
        });

        document.addEventListener('keydown', e => {
            if (e.key === 'Escape') {
                if (!rowMenu.hidden) closeRowMenu({ focusButton: true });
                else if (previewDialog && previewDialog.classList.contains('visible')) closePreviewModal();
                else if (pdfEditor && pdfEditor.isOpen()) pdfEditor.close();
                else if (actionDialog.classList.contains('visible')) closeActionDialog();
            }
        });

        // Initialize UI
        initializeSelectors();
        refreshQueue();
        loadInitialJobs();
        setupDragAndDropListeners();
        updateFormatCounts();
    }

    function showLoginView() {
        if (appContainer) appContainer.style.display = 'none';
        if (loginContainer) loginContainer.style.display = 'flex';
        const errorBanner = document.getElementById('login-error-banner');
        const errorCode = new URLSearchParams(window.location.search).get('error');
        if (errorBanner && errorCode) {
            const messages = {
                auth_not_configured: 'OIDC authentication is not configured yet. Configure auth_settings in config/settings.yml (or set LOCAL_ONLY=True on trusted networks).',
            };
            errorBanner.textContent = messages[errorCode] || `Login error: ${errorCode}`;
            errorBanner.style.display = 'block';
        }
        if (loginButton) loginButton.addEventListener('click', () => { window.location.href = apiUrl('/login'); });
    }

    // --- Entry Point ---
    if (window.APP_CONFIG && (window.APP_CONFIG.local_only_mode || window.APP_CONFIG.user)) {
        initializeApp();
    } else {
        showLoginView();
    }
});
