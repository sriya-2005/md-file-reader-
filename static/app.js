const answerBox = document.querySelector('#answer');
const chunksBox = document.querySelector('#chunks');
const fileList = document.querySelector('#file-list');
const chunkCount = document.querySelector('#chunk-count');
const fileCount = document.querySelector('#file-count');

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
}

function renderChunks(chunks) {
  chunkCount.textContent = `${chunks.length} chunks`;
  const files = [...new Set(chunks.map(chunk => chunk.source_file))];
  fileCount.textContent = files.length;
  fileList.innerHTML = files.map(file => {
    const total = chunks.filter(chunk => chunk.source_file === file).length;
    return `<div class="file-item" data-file="${escapeHtml(file)}"><strong>${escapeHtml(file)}</strong><span>${total}</span><button class="delete-file" type="button" title="Delete this file">×</button></div>`;
  }).join('');
  chunksBox.innerHTML = chunks.length ? chunks.map(chunk => `
    <article class="chunk ${chunk.enabled ? '' : 'disabled'}" data-id="${escapeHtml(chunk.id)}">
      <div class="chunk-top"><span class="chunk-id">${escapeHtml(chunk.id)}</span><span class="chunk-source">${escapeHtml(chunk.source_file)}</span></div>
      <input class="heading" value="${escapeHtml(chunk.heading)}" aria-label="Chunk heading">
      <textarea class="text" rows="5" aria-label="Chunk text">${escapeHtml(chunk.text)}</textarea>
      <div class="chunk-actions">
        <label class="toggle"><input class="enabled" type="checkbox" ${chunk.enabled ? 'checked' : ''}> searchable</label>
        <button class="save" type="button">Save chunk</button>
      </div>
    </article>`).join('') : '<p class="hint">No chunks yet. Add a Markdown file to begin.</p>';
}

async function loadChunks() {
  const response = await fetch('/api/chunks');
  const data = await response.json();
  renderChunks(data.items);
  if (data.total > data.items.length) {
    const notice = document.createElement('p');
    notice.className = 'hint';
    notice.textContent = `Showing the first ${data.items.length} of ${data.total} chunks. Search covers all enabled chunks.`;
    chunksBox.prepend(notice);
  }
}

document.querySelector('#file-input').addEventListener('change', async event => {
  const form = new FormData();
  [...event.target.files].forEach(file => form.append('files', file));
  const response = await fetch('/api/upload', { method: 'POST', body: form });
  const data = await response.json();
  if (!response.ok) return alert(data.error);
  await loadChunks();
  event.target.value = '';
});

fileList.addEventListener('click', async event => {
  if (!event.target.classList.contains('delete-file')) return;
  const item = event.target.closest('.file-item');
  const file = item.dataset.file;
  if (!confirm(`Delete "${file}" and all its chunks? This cannot be undone.`)) return;
  const response = await fetch(`/api/files/${encodeURIComponent(file)}`, { method: 'DELETE' });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    return alert(data.error || 'Could not delete this file.');
  }
  await loadChunks();
});

document.querySelector('#ask-form').addEventListener('submit', async event => {
  event.preventDefault();
  const question = document.querySelector('#question').value.trim();
  answerBox.className = 'answer';
  answerBox.textContent = 'Searching your Markdown library...';
  const response = await fetch('/api/ask', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question}) });
  const data = await response.json();
  if (data.answer) {
    const corrected = data.corrected_question
      ? `<p class="corrected-note">Understood as: "${escapeHtml(data.corrected_question)}"</p>` : '';
    const heading = data.heading
      ? `<p class="answer-heading">${escapeHtml(data.heading.replace(/^#+\s*/, ''))}</p>` : '';
    const literal = (data.answer_literal && data.answer_literal !== data.answer)
      ? `<blockquote class="source-excerpt">${escapeHtml(data.answer_literal)}</blockquote>` : '';
    answerBox.innerHTML = `${corrected}${heading}<p>${escapeHtml(data.answer)}</p>${literal}<small>${escapeHtml(data.source_file)} · ${escapeHtml(data.chunk_id)} · confidence ${data.confidence}</small>`;
  } else {
    answerBox.className = 'answer empty';
    answerBox.textContent = data.message || data.error;
  }
});

chunksBox.addEventListener('click', async event => {
  if (!event.target.classList.contains('save')) return;
  const card = event.target.closest('.chunk');
  const response = await fetch(`/api/chunks/${encodeURIComponent(card.dataset.id)}`, {
    method: 'PATCH', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({heading: card.querySelector('.heading').value, text: card.querySelector('.text').value, enabled: card.querySelector('.enabled').checked})
  });
  event.target.textContent = response.ok ? 'Saved' : 'Retry';
  setTimeout(() => { event.target.textContent = 'Save chunk'; }, 1200);
  if (response.ok) card.classList.toggle('disabled', !card.querySelector('.enabled').checked);
});

loadChunks();
