// Closed-ticket knowledge proposals. Keep the editor and its data in this login only.
(() => {
  const dialog = document.createElement('dialog');
  dialog.id = 'issueReviewDialog';
  dialog.className = 'case-dialog';
  dialog.setAttribute('aria-labelledby', 'issueReviewTitle');
  dialog.innerHTML = `
    <style>
      #issueReviewDialog{max-width:min(620px,94vw);overflow-wrap:anywhere;font-size:14px;line-height:1.55}
      #issueReviewDialog header{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px}
      #issueReviewDialog fieldset{border:0;min-width:0}
      #issueReviewDialog select{font:inherit;color:var(--title);background:var(--bg);border:1px solid var(--border);border-radius:var(--radius-sm);padding:8px}
      #issueReviewDialog :is(select,input,textarea,label){min-width:0}
      #issueReviewDialog textarea{min-height:66px}
      #issueReviewDialog details{border-top:1px solid var(--border);margin-top:10px;padding:10px 0}
      #issueReviewDialog summary{cursor:pointer;color:var(--title)}
      #issueReviewDialog :disabled{opacity:.65;cursor:default}
      #issueReviewDialog .review-change{margin:8px 0;padding-left:10px;border-left:2px solid var(--primary);white-space:pre-wrap}
      #issueReviewDialog [role=status]:not(:empty){position:sticky;bottom:0;background:var(--card);padding:8px 0}
    </style>
    <header><h2 id="issueReviewTitle"></h2><button type="button" class="action-btn secondary">关闭</button></header>
    <div id="issueReviewContent"></div>
    <p role="status" class="case-meta"></p>`;
  document.body.append(dialog);
  const content = dialog.querySelector('#issueReviewContent');
  const notice = dialog.querySelector('[role=status]');
  const features = {
    symptoms:'故障现象', onset_context:'发生工况', audio_during_blackout:'黑屏时听感',
    recovery:'恢复方式', dtc_codes:'故障码'
  };
  const fields = {root_cause:'根因', solution:'处置措施', verification:'验证依据'};
  const choices = {audio_during_blackout:['声音连续','声音同步中断'], recovery:['自行恢复','重启恢复','仍未恢复']};
  let page = 0;

  function clear() {
    page++;
    dialog.close();
    content.replaceChildren();
    dialog.querySelector('h2').textContent = notice.textContent = '';
  }
  dialog.querySelector('header button').onclick = clear;
  dialog.addEventListener('close', () => { if (!dialog.open) clear(); });
  window.clearIssueReviews = clear;

  function begin(title) {
    const id = ++page, generation = accountGeneration;
    content.replaceChildren();
    dialog.querySelector('h2').textContent = title;
    notice.textContent = '正在读取…';
    notice.style.color = '';
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
    return () => dialog.open && generation === accountGeneration && id === page;
  }
  function feedback(message, error=false) {
    notice.style.color = error ? 'var(--danger)' : '';
    notice.textContent = message;
    notice.scrollIntoView({block:'nearest'});
  }
  async function request(path, body) {
    const response = await employeeFetch(BASE+'/api/v1/issue-reviews'+path, {
      method:body ? 'POST' : 'GET', headers:headersFor(store.user_id),
      cache:'no-store', body:body && JSON.stringify(body)
    });
    const result = await response.json();
    if (!response.ok || result.code !== 200) throw new Error(errorText(result, '工单知识请求失败，请重试。'));
    return result.data;
  }
  function input(parent, label, value='', tag='input', limit=160) {
    const node = handoffText(handoffText(parent,'label',label), tag, '');
    node.maxLength = limit;
    node.value = value || '';
    return node;
  }
  function versions(row) {
    return {entity_version:row.entity_version, revision:row.revision};
  }
  function versionText(row) {
    return '工单版本 '+row.entity_version+' · '+(row.revision ? '知识版本 '+row.revision : '首次录入');
  }

  window.openIssueReview = async function edit(row) {
    if (store.role !== 'engineer') return;
    const visible = begin('提交工单知识');
    try {
      const source = await request('/source?issue_no='+encodeURIComponent(row.issue_no.trim()));
      if (!visible()) return;
      notice.textContent = '';
      if (row.issue_id && String(row.issue_id) !== source.issue_id) throw new Error('工单编号已变更，请重新检索。');
      handoffText(content,'p',source.issue_no+' · '+source.title);
      handoffText(content,'p',versionText(source)+(source.synthetic ? ' · 合成样例' : ''),'case-meta');
      if (row.issue_id && (row.revision!==source.revision || row.entity_version!==source.entity_version)) {
        handoffText(content,'p','检索后版本已更新，下方显示最新内容，请重新核对。','handoff-copy');
      }
      if (source.revision && !source.features) {
        handoffText(content,'p','工单已更新，请根据当前版本重新填写并核验全部知识。','handoff-copy');
      }
      if (!source.reviewers.length) throw new Error('当前没有可用的审核人。');
      const form = handoffText(content,'form','');
      const box = handoffText(form,'fieldset','');
      const grid = handoffText(box,'div','','timing-fields');
      const observed = {}, resolution = {};
      for (const [key,label] of Object.entries(features)) {
        const options = choices[key];
        const control = input(grid,label+(key==='symptoms'?'（必填）':''),'',options?'select':'input');
        if (options) {
          control.add(new Option('未记录',''));
          for (const option of options) control.add(new Option(option,option));
        }
        control.value = source.features?.[key] || '';
        observed[key] = control;
      }
      observed.symptoms.required = true;
      observed.dtc_codes.placeholder = '逗号分隔，未扫描留空';
      for (const [key,label] of Object.entries(fields)) {
        const node = input(box,label,source[key],'textarea',2000);
        node.required = true;
        node.rows = 2;
        resolution[key] = node;
      }
      resolution.verification.placeholder = '复测记录编号、工况与结果';
      const reviewer = input(box,'审核人','','select');
      reviewer.required = true;
      reviewer.add(new Option('请选择审核人',''));
      for (const u of source.reviewers) reviewer.add(new Option(u.name+' · '+u.reviewer_id,u.reviewer_id));
      handoffText(box,'p','审核通过后才会更新可检索的工单知识。','case-meta');
      const actions = handoffText(box,'div','','case-actions');
      const submit = handoffText(actions,'button','提交审核','action-btn primary');
      submit.type = 'submit';
      handoffButton(actions,'我的提案',()=>inbox());
      let requestId, lastBody;
      form.onsubmit = async event => {
        event.preventDefault();
        if (!visible() || box.disabled) return;
        const person = source.reviewers.find(u => u.reviewer_id === reviewer.value);
        const values = controls => Object.fromEntries(Object.entries(controls).map(([key,node]) =>
          [key,node.value.trim()]).filter(([,value])=>value));
        const body = {issue_id:source.issue_id, ...versions(source), reviewer_id:person.reviewer_id,
          reviewer_version:person.reviewer_version, features:values(observed), ...values(resolution)};
        if (!body.features.symptoms || Object.keys(fields).some(key => !body[key])) {
          feedback('请填写故障现象、根因、处置措施和验证依据。',true);
          return;
        }
        const signature = JSON.stringify(body);
        if (signature !== lastBody) { requestId = uiID(); lastBody = signature; }
        box.disabled = true;
        feedback('正在提交…');
        try {
          const result = await request('', {...body, request_id:requestId});
          if (visible()) await inbox(result.review_id,'已提交给 '+result.reviewer+'。');
        } catch (error) {
          if (visible()) { box.disabled = false; feedback(error.message,true); }
        }
      };
    } catch (error) {
      if (visible()) {
        handoffButton(content,'返回我的提案',()=>inbox());
        feedback(error.message,true);
      }
    }
  };

  function showProposal(parent,row) {
    handoffText(parent,'p',versionText(row)+(row.synthetic?' · 合成样例':'')+' · '+row.submitter+' 提交给 '+row.reviewer,'case-meta');
    handoffText(parent,'p','提交于 '+row.submitted_at.slice(0,16).replace('T',' '),'case-meta');
    for (const [key,label] of Object.entries({...features,...fields})) {
      const read = version => (key in features ? version?.features?.[key] : version?.[key]) || '';
      const old = read(row.previous), next = read(row.proposed);
      if (!old && !next) continue;
      const changed = row.previous && old !== next;
      const block = handoffText(parent,'div','',changed?'review-change':'handoff-copy');
      handoffText(block,'strong',label);
      if (changed) handoffText(block,'p','原文　'+(old || '未记录'),'case-meta');
      handoffText(block,'p',(changed?'提案　':'')+(next || '未记录'));
    }
    if (row.reviewed_at) {
      handoffText(parent,'p','审核意见　'+row.comment,'handoff-copy');
      handoffText(parent,'p','审核于 '+row.reviewed_at.slice(0,16).replace('T',' ')+
        (row.published_revision ? ' · 已发布知识版本 '+row.published_revision : ''),'case-meta');
    }
  }

  function reviewControls(parent, row, visible) {
    const box = handoffText(parent,'fieldset','');
    const comment = input(box,'审核意见（必填）','','textarea',2000);
    comment.rows = 2;
    comment.placeholder = '说明复核依据或需补充的内容';
    const actions = handoffText(box,'div','','case-actions');
    async function decide(status) {
      if (!visible() || box.disabled) return;
      if (!comment.value.trim()) { comment.focus(); feedback('请填写审核意见。',true); return; }
      box.disabled = true;
      feedback('正在保存审核结果…');
      try {
        const result = await request('/'+row.review_id+'/decision',{...versions(row),status,comment:comment.value.trim()});
        if (!visible()) return;
        if (result.status === 'approved') {
          window.dispatchEvent(new CustomEvent('issue-knowledge-published',{detail:{
            issue_id:row.issue_id, issue_no:row.issue_no, revision:result.published_revision
          }}));
        }
        await inbox(result.review_id,result.status === 'approved' ? '已通过，新版本可供检索。' : '已驳回，原知识保持不变。');
      } catch (error) {
        if (visible()) { box.disabled = false; feedback(error.message,true); }
      }
    }
    handoffButton(actions,'通过并发布',()=>decide('approved'),true);
    handoffButton(actions,'驳回',()=>decide('rejected'));
  }

  async function inbox(focusId, message='') {
    if (!['engineer','admin'].includes(store.role)) return;
    const admin = store.role === 'admin';
    const visible = begin(admin ? '工单知识审核' : '我的工单知识提案');
    if (!admin) {
      const form = handoffText(content,'form','');
      const number = input(form,'已闭环或已验证的工单号','','input',50);
      number.required = true;
      handoffText(form,'button','新增或修订知识','action-btn primary').type = 'submit';
      form.onsubmit = event => {
        event.preventDefault();
        if (visible() && number.value.trim()) window.openIssueReview({issue_no:number.value.trim()});
      };
    }
    async function load(before) {
      try {
        const rows = await request(before?'?before='+encodeURIComponent(before):'');
        if (!visible()) return;
        notice.textContent = message || (!before && !rows.length ? '暂无提案。' : '');
        for (const row of rows) {
          const entry = handoffText(content,'details','');
          const status = row.stale ? '版本已过期' : {pending:'待审核',approved:'已通过',rejected:'已驳回'}[row.status];
          handoffText(entry,'summary',status+' · '+row.issue_no+' · '+row.title);
          entry.open = row.review_id === focusId;
          showProposal(entry,row);
          if (row.stale) handoffText(entry,'p','版本已更新，请按最新工单重新提交。','case-meta');
          if (admin && row.status === 'pending' && !row.stale) reviewControls(entry,row,visible);
          if (!admin && (row.stale || row.status === 'rejected')) {
            handoffButton(entry,'重新核对工单',()=>window.openIssueReview({issue_no:row.issue_no}));
          }
        }
        if (rows.length === 50) {
          const more = handoffButton(content,'加载更早的提案',()=>{ more.remove(); load(rows.at(-1).review_id); });
        }
      } catch (error) {
        if (visible()) feedback(error.message,true);
      }
    }
    await load();
  }
  window.openReviewInbox = () => inbox();
})();
