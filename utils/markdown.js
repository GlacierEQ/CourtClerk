// Markdown -> sanitised HTML, rendered on the server so the browser never has to parse
// model output (and so raw "**" never reaches the page).
const { Marked } = require('marked');
const sanitizeHtml = require('sanitize-html');

const marked = new Marked({ gfm: true, breaks: true });

const SANITIZE = {
  allowedTags: ['p', 'br', 'strong', 'em', 'b', 'i', 'u', 's', 'del', 'ul', 'ol', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'blockquote', 'code', 'pre', 'hr', 'a', 'table', 'thead', 'tbody', 'tr', 'th', 'td', 'sup', 'span'],
  allowedAttributes: {
    a: ['href', 'title', 'target', 'rel'],
    sup: ['class', 'data-cite'],
    span: ['class'],
    th: ['align'],
    td: ['align'],
    ol: ['start']
  },
  allowedSchemes: ['http', 'https', 'mailto'],
  allowedSchemesAppliedToAttributes: ['href'],
  transformTags: {
    a: sanitizeHtml.simpleTransform('a', { target: '_blank', rel: 'noopener noreferrer' })
  }
};

/**
 * @param {string} text  Markdown
 * @param {{citations?: boolean}} [opts]  turn "[2]" into a clickable citation marker
 */
function renderMarkdown(text, { citations = false } = {}) {
  let html = marked.parse(String(text || ''));
  if (citations) {
    // Bare [n] or [n, m] markers only, never markdown links "[text](url)" (already <a> here).
    html = html.replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\](?!\()/g, (m, list) =>
      list.split(',').map(n => `<sup class="cite" data-cite="${n.trim()}">${n.trim()}</sup>`).join('')
    );
  }
  return sanitizeHtml(html, SANITIZE);
}

module.exports = { renderMarkdown };
