document.getElementById('submit').addEventListener('click', async () => {
  const q = document.getElementById('question').value.trim();
  const result = document.getElementById('result');
  const execBtn = document.getElementById('execute');
  if (!q) {
    result.textContent = 'Please enter a question.';
    return;
  }
  result.textContent = 'Generating...';
  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q })
    });
    if (!res.ok) {
      const err = await res.json();
      result.textContent = 'Error: ' + JSON.stringify(err);
      return;
    }
    const data = await res.json();
    result.textContent = data.sql || JSON.stringify(data);
    // enable execute button when SQL is available
    if (data.sql && execBtn) {
      execBtn.disabled = false;
    }
  } catch (e) {
    result.textContent = 'Request failed: ' + e.message;
  }
});

document.getElementById('execute').addEventListener('click', async () => {
  const sql = document.getElementById('result').textContent.trim();
  const table = document.getElementById('table');
  if (!sql || sql === '(no output)') {
    table.textContent = 'No SQL to execute.';
    return;
  }
  table.textContent = 'Executing...';
  try {
    const res = await fetch('/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sql })
    });
    if (!res.ok) {
      const err = await res.json();
      table.textContent = 'Error: ' + JSON.stringify(err);
      return;
    }
    const data = await res.json();
    // render table
    if (!data.columns || data.columns.length === 0) {
      table.textContent = '(no rows)';
      return;
    }
    let html = '<table class="result-table"><thead><tr>';
    for (const c of data.columns) html += `<th>${c}</th>`;
    html += '</tr></thead><tbody>';
    for (const row of data.rows) {
      html += '<tr>';
      for (const cell of row) html += `<td>${cell}</td>`;
      html += '</tr>';
    }
    html += '</tbody></table>';
    table.innerHTML = html;
  } catch (e) {
    table.textContent = 'Request failed: ' + e.message;
  }
});
