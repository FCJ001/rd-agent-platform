(() => {
  const dialog = document.getElementById('historyDialog');
  const form = document.getElementById('historySearch');
  const input = document.getElementById('historyQuery');
  const output = document.getElementById('historyResults');
  let requestNo = 0;

  function add(parent, tag, label = '', css = '') {
    const node = document.createElement(tag);
    node.textContent = label;
    if (css) node.className = css;
    parent.append(node);
    return node;
  }

  function results(parent, data, compact = false) {
    if (data.unavailable) {
      add(parent, 'p', '暂时无法读取历史工单，现场记录仍可使用。', 'case-meta');
      return;
    }
    const meta = '可见 ' + data.available + ' 条闭环工单，其中 ' + data.synthetic_count + ' 条为合成样例。';
    add(parent, 'p', meta, 'case-meta');
    if (!data.items.length) {
      add(parent, 'p', '未找到相似工单。可尝试输入具体现象或故障码。');
      return;
    }
    add(parent, 'p', '历史经验仅供排查参考，须结合本次试验验证。', 'case-meta');
    for (const [i, row] of data.items.entries()) {
      const detail = add(parent, 'details', '', 'history-hit');
      const summary = add(detail, 'summary');
      add(summary, 'strong', row.root_cause);
      add(summary, 'span', row.issue_no + (row.synthetic ? ' · 合成样例' : ' · 已审核'), 'case-meta');
      add(detail, 'p', row.title);
      const values = [['相同点', row.matches.join('、')], ['差异', row.differences.join('、')],
                      ['处理方案', row.solution], ['复测结果', row.verification]];
      for (const [label, text] of values) {
        if (!text) continue;
        const line = add(detail, 'p');
        add(line, 'b', label + '　');
        line.append(document.createTextNode(text));
      }
      if (store.role === 'engineer') {
        const button = add(detail, 'button', '提交修订');
        button.type = 'button';
        button.onclick = () => window.openIssueReview(row);
      }
      if (!compact && i === 0) detail.open = true;
    }
  }

  async function search() {
    if (!input.value.trim()) return input.focus();
    const generation = accountGeneration, current = ++requestNo;
    const active = () => dialog.open && current === requestNo && generation === accountGeneration;
    output.textContent = '正在检索可见工单…';
    try {
      const response = await employeeFetch(BASE + '/api/v1/issues/history/search', {
        method: 'POST', headers: headersFor(store.user_id), body: JSON.stringify({query:input.value.trim()})
      });
      if (!response.ok) throw new Error();
      const payload = await response.json();
      if (!active()) return;
      output.replaceChildren();
      results(output, payload.data);
    } catch {
      if (active()) output.textContent = '历史工单查询失败，请稍后重试。';
    }
  }
  window.renderIssueHistory = results;
  document.getElementById('openHistory').onclick = () => {
    const view = caseViews.get(store.activeSid);
    const known = Object.values(view?.slots || {}).filter(s => s.status === 'known').flatMap(s => s.values);
    input.value = known.join('，').slice(0, 500) || '中控屏黑屏，重启恢复';
    dialog.showModal();
    input.select();
    search();
  };
  form.onsubmit = e => { e.preventDefault(); search(); };
  document.getElementById('reviewInbox').onclick = () => window.openReviewInbox();
  dialog.onclose = () => { ++requestNo; form.reset(); output.replaceChildren(); };
  window.addEventListener('issue-knowledge-published', () => {
    if (dialog.open) search();
    for (const [id, view] of caseViews) {
      if (view.issue_history) caseViews.set(id, {...view, issue_history:undefined});
    }
    const session = currentSession();
    if (session?.caseId) refreshCase(session);
  });
})();
