// Overlay to merge PDFs and to rearrange, rotate and remove their pages. The pages stay on the
// server; the editor only keeps the order and shows an image of each page.
window.createPdfEditor = ({ authFetch, apiUrl, errorDetail, uploadPdf, onCreated }) => {
    const overlay = document.getElementById('pdf-editor');
    const grid = document.getElementById('pdf-editor-pages');
    const status = document.getElementById('pdf-editor-status');
    const fileInput = document.getElementById('pdf-editor-files');
    const nameInput = document.getElementById('pdf-editor-name');
    const splitInput = document.getElementById('pdf-editor-split');
    const saveButton = document.getElementById('pdf-editor-save');
    const commandButtons = overlay.querySelectorAll('[data-pdf-command]');
    const compressChoices = new Choices(document.getElementById('pdf-editor-compress'), { searchEnabled: false, shouldSort: false, itemSelectText: '' });

    let pages = []; // { jobId, page, rotate, element }, in the order of the result
    let selected = new Set();
    let history = [];
    let anchor = null; // last clicked page, for selecting a range
    let dragged = null;
    let loading = 0;
    let session = 0; // answers for an editor that was closed are ignored
    let message = '';

    const isOpen = () => overlay.classList.contains('visible');

    function update() {
        for (const [index, page] of pages.entries()) {
            page.element.setAttribute('aria-selected', String(selected.has(page)));
            page.element.setAttribute('aria-label', `${page.title}, position ${index + 1} of ${pages.length}`);
            page.element.querySelector('img').style.transform = page.rotate ? `rotate(${page.rotate}deg)` : '';
        }
        const texts = [`${pages.length} page${pages.length === 1 ? '' : 's'}`];
        if (selected.size) texts.push(`${selected.size} selected`);
        if (loading) texts.push('loading…');
        status.textContent = message || texts.join(', ');
        commandButtons.forEach(button => {
            const command = button.dataset.pdfCommand;
            if (command === 'all') button.textContent = pages.length && selected.size === pages.length ? 'Select none' : 'Select all';
            button.disabled = command === 'all' ? !pages.length : command === 'undo' ? !history.length : command !== 'add' && !selected.size;
        });
        saveButton.disabled = !pages.length || loading > 0;
    }

    // Puts the elements in the order of the pages; only moves what is not in place already.
    function arrange() {
        const wanted = new Set(pages.map(page => page.element));
        [...grid.children].forEach(element => { if (!wanted.has(element)) element.remove(); });
        pages.forEach((page, index) => {
            if (grid.children[index] !== page.element) grid.insertBefore(page.element, grid.children[index] || null);
        });
    }

    function remember() {
        history.push(pages.map(page => ({ page, rotate: page.rotate })));
        if (history.length > 100) history.shift();
    }

    function undo() {
        const before = history.pop();
        if (!before) return;
        pages = before.map(({ page, rotate }) => { page.rotate = rotate; return page; });
        selected = new Set(pages.filter(page => selected.has(page)));
        arrange();
        update();
    }

    function rotate(degrees) {
        remember();
        selected.forEach(page => { page.rotate = (page.rotate + degrees + 360) % 360; });
        update();
    }

    function remove() {
        if (!selected.size) return;
        remember();
        pages = pages.filter(page => !selected.has(page));
        selected.clear();
        arrange();
        update();
    }

    // Moves the selected pages together in front of the page at `index` (counted before the move).
    function moveSelected(index) {
        const moving = pages.filter(page => selected.has(page));
        const target = pages.slice(0, index).filter(page => !selected.has(page)).length;
        const rest = pages.filter(page => !selected.has(page));
        const next = [...rest.slice(0, target), ...moving, ...rest.slice(target)];
        if (next.every((page, i) => page === pages[i])) return;
        remember();
        pages = next;
        const focused = document.activeElement;
        arrange();
        if (grid.contains(focused)) focused.focus(); // moving an element drops its focus
        update();
    }

    function step(direction) {
        const positions = pages.map((page, index) => (selected.has(page) ? index : -1)).filter(index => index >= 0);
        if (!positions.length) return;
        if (direction < 0) moveSelected(Math.max(0, positions[0] - 1));
        else moveSelected(Math.min(pages.length, positions[positions.length - 1] + 2));
        pages.find(page => selected.has(page)).element.scrollIntoView({ block: 'nearest' });
    }

    function select(page, event) {
        if (event.shiftKey && anchor && pages.includes(anchor)) {
            const [from, to] = [pages.indexOf(anchor), pages.indexOf(page)].sort((a, b) => a - b);
            pages.slice(from, to + 1).forEach(p => selected.add(p));
        } else {
            if (!selected.delete(page)) selected.add(page);
            anchor = page;
        }
        update();
    }

    function createPage(jobId, number, name) {
        const element = document.createElement('div');
        element.className = 'pdf-page';
        element.draggable = true;
        element.tabIndex = 0;
        element.setAttribute('role', 'option');
        const box = document.createElement('div');
        box.className = 'pdf-page-image';
        const image = document.createElement('img');
        image.loading = 'lazy';
        image.draggable = false;
        image.alt = '';
        image.src = apiUrl(`/preview/${encodeURIComponent(jobId)}/pages/${number}`);
        box.append(image);
        const label = document.createElement('span');
        label.className = 'pdf-page-label';
        label.textContent = `${number} · ${name}`;
        element.append(box, label);
        element.title = `${name}, page ${number}`;
        const page = { jobId, page: number, rotate: 0, element, title: element.title };
        element.addEventListener('click', event => select(page, event));
        element.addEventListener('dragstart', event => {
            dragged = page;
            if (!selected.has(page)) selected = new Set([page]);
            event.dataTransfer.effectAllowed = 'move';
            event.dataTransfer.setData('text/plain', ''); // Firefox needs data to start dragging
            selected.forEach(p => p.element.classList.add('moving'));
            update();
        });
        element.addEventListener('dragend', () => {
            dragged = null;
            clearDropMarks();
            pages.forEach(p => p.element.classList.remove('moving'));
        });
        page.element.pdfPage = page;
        return page;
    }

    function clearDropMarks() {
        grid.querySelectorAll('.drop-before, .drop-after').forEach(element => element.classList.remove('drop-before', 'drop-after'));
    }

    // The page next to the pointer and whether the drop goes behind it.
    function dropTarget(event) {
        const element = event.target.closest('.pdf-page');
        if (element) {
            const rect = element.getBoundingClientRect();
            return { element, after: event.clientX > rect.left + rect.width / 2 };
        }
        return pages.length ? { element: pages[pages.length - 1].element, after: true } : null;
    }

    async function addJob(job) {
        const current = session;
        loading++;
        update();
        try {
            const response = await authFetch(`/preview/${encodeURIComponent(job.id)}`);
            if (!response.ok) throw new Error(await errorDetail(response, 'The PDF could not be opened.'));
            const info = await response.json();
            if (current !== session) return;
            if (info.kind !== 'pdf') throw new Error(info.reason || 'The PDF could not be opened.');
            const name = job.original_filename || 'PDF';
            if (pages.length) remember();
            else nameInput.value = name.replace(/\.[^.]+$/, '');
            for (let number = 1; number <= info.pages; number++) pages.push(createPage(job.id, number, name));
            arrange();
        } finally {
            if (current === session) {
                loading--;
                update();
            }
        }
    }

    async function addFiles(files) {
        const current = session;
        // One after the other: the pages should be in the order of the files.
        for (const file of files) {
            loading++;
            update();
            try {
                const job = await uploadPdf(file, percent => {
                    if (current !== session) return;
                    message = `Uploading ${file.name}: ${percent} %`;
                    update();
                });
                if (current !== session) return;
                message = '';
                await addJob(job);
            } catch (error) {
                if (current !== session || error.message === 'Session expired') return;
                message = '';
                alert(`${file.name}: ${error.message}`);
            } finally {
                if (current === session) {
                    message = '';
                    loading--;
                    update();
                }
            }
        }
    }

    async function save() {
        const current = session;
        const splitEvery = splitInput.value ? Number(splitInput.value) : 0;
        if (!Number.isInteger(splitEvery) || splitEvery < 0) return alert('Pages per file must be a whole number.');
        saveButton.disabled = true;
        try {
            const response = await authFetch('/api/v1/pdf/edit', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    pages: pages.map(page => ({ job_id: page.jobId, page: page.page, rotate: page.rotate })),
                    split_every: splitEvery,
                    compress: compressChoices.getValue(true) || '',
                    name: nameInput.value.trim() ? `${nameInput.value.trim()}.pdf` : '',
                }),
            });
            if (!response.ok) throw new Error(await errorDetail(response, 'The PDF could not be created.'));
            const job = await response.json();
            onCreated(job);
            if (current === session) close();
        } catch (error) {
            if (error.message !== 'Session expired') alert(error.message);
        } finally {
            if (current === session) update();
        }
    }

    function close() {
        session++;
        overlay.classList.remove('visible');
        grid.replaceChildren(); // also stops loading images
        pages = [];
        selected.clear();
        history = [];
        loading = 0;
        message = '';
    }

    function closeAfterAsking() {
        if (history.length && !confirm('Close the editor? The new order of the pages is lost.')) return;
        close();
    }

    function open({ jobs = [], files = [] }) {
        close();
        splitInput.value = '';
        nameInput.value = '';
        compressChoices.setChoiceByValue('');
        overlay.classList.add('visible');
        update();
        jobs.forEach(job => addJob(job).catch(error => { if (error.message !== 'Session expired') alert(error.message); }));
        if (files.length) addFiles(files);
    }

    const commands = {
        add: () => fileInput.click(),
        all: () => { selected = new Set(selected.size === pages.length ? [] : pages); update(); },
        left: () => rotate(-90),
        right: () => rotate(90),
        back: () => step(-1),
        forth: () => step(1),
        remove,
        undo,
    };
    commandButtons.forEach(button => button.addEventListener('click', () => commands[button.dataset.pdfCommand]()));
    fileInput.addEventListener('change', () => {
        addFiles([...fileInput.files]);
        fileInput.value = '';
    });
    saveButton.addEventListener('click', save);
    document.getElementById('pdf-editor-close').addEventListener('click', closeAfterAsking);

    grid.setAttribute('role', 'listbox');
    grid.setAttribute('aria-multiselectable', 'true');
    grid.setAttribute('aria-label', 'Pages');
    grid.addEventListener('keydown', event => {
        const page = event.target.pdfPage;
        if (!page) return;
        const horizontal = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
        if (event.key === ' ' || event.key === 'Enter') select(page, event);
        else if (event.key === 'Delete' || event.key === 'Backspace') remove();
        else if (horizontal && event.altKey) step(horizontal);
        else if (horizontal) pages[pages.indexOf(page) + horizontal]?.element.focus();
        else return;
        event.preventDefault();
    });

    // Handled here, so the page behind doesn't show its "drop files" screen.
    ['dragenter', 'dragleave', 'dragover', 'drop'].forEach(type => overlay.addEventListener(type, event => event.stopPropagation()));
    overlay.addEventListener('dragover', event => {
        event.preventDefault();
        if (!dragged) return;
        clearDropMarks();
        const target = grid.contains(event.target) && dropTarget(event);
        if (target) target.element.classList.add(target.after ? 'drop-after' : 'drop-before');
        const rect = grid.getBoundingClientRect();
        if (event.clientY < rect.top + 40) grid.scrollTop -= 12;
        else if (event.clientY > rect.bottom - 40) grid.scrollTop += 12;
    });
    overlay.addEventListener('drop', event => {
        event.preventDefault();
        clearDropMarks();
        if (event.dataTransfer.files.length) {
            addFiles([...event.dataTransfer.files]);
        } else if (dragged && grid.contains(event.target)) {
            const target = dropTarget(event);
            if (target) moveSelected(pages.indexOf(target.element.pdfPage) + (target.after ? 1 : 0));
        }
    });

    return { open, isOpen, close: closeAfterAsking };
};
