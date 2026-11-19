// static/js/settings.js
document.addEventListener('DOMContentLoaded', () => {
    const settingsForm = document.getElementById('settings-form');
    const saveStatus = document.getElementById('save-status');
    const clearHistoryBtn = document.getElementById('clear-history-btn');
    const deleteFilesBtn = document.getElementById('delete-files-btn');

    // --- Save Settings --- (the form is only rendered for administrators)
    const testOidcBtn = document.getElementById('test-oidc-btn');
    const oidcTestResult = document.getElementById('oidc-test-result');
    const authMetadataUrlInput = document.getElementById('auth-metadata-url');

    if (testOidcBtn && oidcTestResult) {
        testOidcBtn.addEventListener('click', async () => {
            const metadataUrl = (authMetadataUrlInput?.value || '').trim();
            oidcTestResult.textContent = 'Testing OIDC discovery URL...';
            oidcTestResult.classList.remove('success', 'error', 'warning');
            testOidcBtn.disabled = true;
            try {
                const response = await fetch('/settings/test-oidc', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ oidc_server_metadata_url: metadataUrl }),
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || `Server returned HTTP ${response.status}.`);
                }
                if (!data.ok) {
                    oidcTestResult.textContent = data.error || 'OIDC discovery check failed.';
                    oidcTestResult.classList.add('error');
                    return;
                }
                const pkceNote = data.pkce_s256_supported
                    ? 'PKCE S256 supported'
                    : 'PKCE S256 not advertised (verify provider supports PKCE or disable PKCE below)';
                const extras = [
                    data.userinfo_endpoint ? 'userinfo' : 'id_token-only',
                    data.end_session_endpoint ? 'RP logout' : 'local logout only',
                ].join(', ');
                oidcTestResult.textContent = `Connected to ${data.issuer} — ${pkceNote} (${extras}).`;
                oidcTestResult.classList.add(data.pkce_s256_supported ? 'success' : 'warning');
            } catch (error) {
                oidcTestResult.textContent = `Error: ${error.message}`;
                oidcTestResult.classList.add('error');
            } finally {
                testOidcBtn.disabled = false;
            }
        });
    }

    if (settingsForm) settingsForm.addEventListener('submit', async (event) => {
        event.preventDefault();
        saveStatus.textContent = 'Saving...';
        saveStatus.classList.remove('success', 'error');

        const settingsObject = {};
        const elements = Array.from(settingsForm.elements);

        for (const el of elements) {
            if (!el.name || el.type === 'submit') continue; // Skip elements without a name and submit buttons

            let value;
            const keys = el.name.split('.');

            // Determine value based on element type
            if (el.type === 'checkbox') {
                value = el.checked;
            } else if (el.name.endsWith('.command_template')) {
                value = el.value;
            } else if (el.name.endsWith('.supported_input') || el.name === 'app_settings.allowed_all_extensions' || el.name === 'auth_settings.admin_users' || el.name === 'auth_settings.allowed_users' || el.name === 'auth_settings.allowed_domains' || el.name === 'webhook_settings.allowed_callback_urls') {
                // Convert comma-separated text into an array of strings
                value = el.value.split(',')
                    .map(item => item.trim())
                    .filter(item => item); // Remove empty strings from the list
            } else if (el.name.endsWith('.formats')) {
                // Parse key:value pairs from textarea
                const lines = el.value.split('\n');
                const formatsObj = {};
                for (const line of lines) {
                    const parts = line.split(':');
                    if (parts.length >= 2) {
                        const key = parts[0].trim();
                        const value = parts.slice(1).join(':').trim();
                        if (key) {
                            formatsObj[key] = value;
                        }
                    }
                }
                value = formatsObj;
            } else if (el.tagName === 'TEXTAREA' && !el.name.endsWith('.command_template')) {
                // For any other text area, assume it's a comma separated list
                value = el.value.split(',')
                    .map(item => item.trim())
                    .filter(item => item);
            } else if (el.type === 'number') {
                value = parseFloat(el.value);
                if (isNaN(value)) {
                    value = null; // Represent empty number fields as null
                }
            } else {
                value = el.value;
            }

            // Build nested object from dot-notation name
            let current = settingsObject;
            keys.forEach((k, index) => {
                if (index === keys.length - 1) {
                    current[k] = value;
                } else {
                    if (!current[k]) {
                        current[k] = {};
                    }
                    current = current[k];
                }
            });
        }

        try {
            const response = await fetch('/settings/save', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(settingsObject)
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));
                throw new Error(errorData.detail || 'Failed to save settings.');
            }

            saveStatus.textContent = 'Settings saved successfully!';
            saveStatus.classList.add('success');

        } catch (error) {
            saveStatus.textContent = `Error: ${error.message}`;
            saveStatus.classList.add('error');
            console.error('Error saving settings:', error);
        } finally {
            setTimeout(() => {
                saveStatus.textContent = '';
                saveStatus.classList.remove('success', 'error');
            }, 5000);
        }
    });

    // --- Clear History --- 
    clearHistoryBtn.addEventListener('click', async () => {
        if (!confirm('ARE YOU SURE?\n\nThis will permanently delete all your job history records and their processed files.')) {
            return;
        }
        try {
            const response = await fetch('/settings/clear-history', { method: 'POST' });
            if (!response.ok) throw new Error('Server responded with an error.');
            const result = await response.json();
            alert(`Success: ${result.deleted_count} job records and ${result.files_deleted ?? 0} files have been deleted.`);
        } catch (error) {
            alert('An error occurred while clearing history.');
            console.error(error);
        }
    });

    // --- Delete Files --- 
    deleteFilesBtn.addEventListener('click', async () => {
        if (!confirm('ARE YOU SURE?\n\nThis will permanently delete the processed files of all your jobs.')) {
            return;
        }
        try {
            const response = await fetch('/settings/delete-files', { method: 'POST' });
            if (!response.ok) throw new Error('Server responded with an error.');
            const result = await response.json();
            alert(`Success: ${result.deleted_count} files have been deleted.`);
        } catch (error) {
            alert('An error occurred while deleting files.');
            console.error(error);
        }
    });

    // --- API Keys ---
    const apiKeyForm = document.getElementById('api-key-create-form');
    const apiKeyNameInput = document.getElementById('api-key-name');
    const apiKeyStatus = document.getElementById('api-key-status');
    const newApiKeyBox = document.getElementById('new-api-key-box');
    const newApiKeyValue = document.getElementById('new-api-key-value');
    const copyApiKeyBtn = document.getElementById('copy-api-key-btn');
    const apiKeysTbody = document.getElementById('api-keys-tbody');

    function formatIsoDate(iso) {
        if (!iso) return 'Never';
        const dt = new Date(iso);
        return Number.isNaN(dt.getTime()) ? iso : dt.toLocaleString();
    }

    function setApiKeyStatus(text, type) {
        if (!apiKeyStatus) return;
        apiKeyStatus.textContent = text;
        apiKeyStatus.classList.remove('success', 'error');
        if (type) apiKeyStatus.classList.add(type);
    }

    function renderApiKeys(keys) {
        if (!apiKeysTbody) return;
        apiKeysTbody.textContent = '';
        if (!keys || keys.length === 0) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 5;
            td.className = 'api-keys-empty';
            td.textContent = 'No active API keys yet.';
            tr.appendChild(td);
            apiKeysTbody.appendChild(tr);
            return;
        }
        for (const key of keys) {
            const tr = document.createElement('tr');

            const nameTd = document.createElement('td');
            nameTd.textContent = key.name;
            tr.appendChild(nameTd);

            const prefixTd = document.createElement('td');
            const code = document.createElement('code');
            code.textContent = `${key.key_prefix}...`;
            prefixTd.appendChild(code);
            tr.appendChild(prefixTd);

            const createdTd = document.createElement('td');
            createdTd.textContent = formatIsoDate(key.created_at);
            tr.appendChild(createdTd);

            const lastUsedTd = document.createElement('td');
            lastUsedTd.textContent = formatIsoDate(key.last_used_at);
            tr.appendChild(lastUsedTd);

            const actionTd = document.createElement('td');
            actionTd.className = 'api-key-actions-cell';
            const revokeBtn = document.createElement('button');
            revokeBtn.type = 'button';
            revokeBtn.className = 'button-danger button-small';
            revokeBtn.dataset.revokeKeyId = key.id;
            revokeBtn.dataset.revokeKeyName = key.name;
            revokeBtn.textContent = 'Revoke';
            actionTd.appendChild(revokeBtn);
            tr.appendChild(actionTd);

            apiKeysTbody.appendChild(tr);
        }
    }

    async function loadApiKeys() {
        if (!apiKeysTbody) return;
        try {
            const response = await fetch('/api/v1/api-keys');
            if (!response.ok) throw new Error('Failed to load API keys.');
            renderApiKeys(await response.json());
        } catch (error) {
            apiKeysTbody.textContent = '';
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 5;
            td.className = 'api-keys-empty';
            td.textContent = 'Could not load API keys.';
            tr.appendChild(td);
            apiKeysTbody.appendChild(tr);
            console.error(error);
        }
    }

    if (apiKeyForm) {
        loadApiKeys();
        apiKeyForm.addEventListener('submit', async (event) => {
            event.preventDefault();
            const name = (apiKeyNameInput.value || '').trim();
            if (!name) return;
            setApiKeyStatus('Creating API key...', '');
            try {
                const response = await fetch('/api/v1/api-keys', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name }),
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || 'Failed to create API key.');
                }
                apiKeyNameInput.value = '';
                newApiKeyValue.textContent = data.api_key || '';
                newApiKeyBox.classList.remove('hidden');
                setApiKeyStatus('API key created.', 'success');
                await loadApiKeys();
            } catch (error) {
                setApiKeyStatus(`Error: ${error.message}`, 'error');
            }
        });
    }

    if (copyApiKeyBtn && newApiKeyValue) {
        copyApiKeyBtn.addEventListener('click', async () => {
            const value = newApiKeyValue.textContent || '';
            if (!value) return;
            try {
                await navigator.clipboard.writeText(value);
                copyApiKeyBtn.textContent = 'Copied!';
                setTimeout(() => { copyApiKeyBtn.textContent = 'Copy'; }, 2000);
            } catch (error) {
                const selection = window.getSelection();
                const range = document.createRange();
                range.selectNodeContents(newApiKeyValue);
                selection.removeAllRanges();
                selection.addRange(range);
                copyApiKeyBtn.textContent = 'Selected';
                setTimeout(() => { copyApiKeyBtn.textContent = 'Copy'; }, 2000);
            }
        });
    }

    if (apiKeysTbody) {
        apiKeysTbody.addEventListener('click', async (event) => {
            const btn = event.target.closest('button[data-revoke-key-id]');
            if (!btn) return;
            const keyId = btn.dataset.revokeKeyId;
            const keyName = btn.dataset.revokeKeyName || keyId;
            if (!confirm(`Revoke API key "${keyName}"?\n\nAny clients using this key will immediately stop authenticating.`)) {
                return;
            }
            btn.disabled = true;
            try {
                const response = await fetch(`/api/v1/api-keys/${encodeURIComponent(keyId)}`, { method: 'DELETE' });
                if (!response.ok) {
                    const data = await response.json().catch(() => ({}));
                    throw new Error(data.detail || 'Failed to revoke API key.');
                }
                setApiKeyStatus(`Revoked "${keyName}".`, 'success');
                await loadApiKeys();
            } catch (error) {
                btn.disabled = false;
                setApiKeyStatus(`Error: ${error.message}`, 'error');
            }
        });
    }
});
