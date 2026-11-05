// Tokenisation shared by BM25 and the citation detector.
//
// Legal identifiers must survive intact ("498a", "66e", "13b", "138"), so tokens are
// runs of [a-z0-9]. Words are stemmed with the classic Porter algorithm so that
// "punishment", "punished" and "punishable" meet.

const STOPWORDS = new Set(
  ('a about above after again against all am an and any are as at be because been before being below between both but by ' +
    'can could did do does doing down during each few for from further had has have having he her here hers herself him ' +
    'himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other ' +
    'our ours ourselves out over own same she should so some such than that the their theirs them themselves then there ' +
    'these they this those through to too under until up very was we were what when where which while who whom why will ' +
    'with would you your yours yourself yourselves shall may also any such said thereof therein whereas hereby within ' +
    'kya hai hain ka ki ke ko se me mein aur ya to bhi par')
    .split(/\s+/)
);

// --- Porter stemmer (M.F. Porter, 1980) ---
const step2list = { ational: 'ate', tional: 'tion', enci: 'ence', anci: 'ance', izer: 'ize', bli: 'ble', alli: 'al', entli: 'ent', eli: 'e', ousli: 'ous', ization: 'ize', ation: 'ate', ator: 'ate', alism: 'al', iveness: 'ive', fulness: 'ful', ousness: 'ous', aliti: 'al', iviti: 'ive', biliti: 'ble', logi: 'log' };
const step3list = { icate: 'ic', ative: '', alize: 'al', iciti: 'ic', ical: 'ic', ful: '', ness: '' };
const c = '[^aeiou]', v = '[aeiouy]', C = c + '[^aeiouy]*', V = v + '[aeiou]*';
const mgr0 = new RegExp('^(' + C + ')?' + V + C);
const meq1 = new RegExp('^(' + C + ')?' + V + C + '(' + V + ')?$');
const mgr1 = new RegExp('^(' + C + ')?' + V + C + V + C);
const sV = new RegExp('^(' + C + ')?' + v);

function stem(w) {
  if (w.length < 3 || /\d/.test(w)) return w;
  let stemPart, suffix, re, re2, re3, re4;
  const firstch = w[0];
  if (firstch === 'y') w = 'Y' + w.slice(1);
  re = /^(.+?)(ss|i)es$/; re2 = /^(.+?)([^s])s$/;
  if (re.test(w)) w = w.replace(re, '$1$2');
  else if (re2.test(w)) w = w.replace(re2, '$1$2');
  re = /^(.+?)eed$/; re2 = /^(.+?)(ed|ing)$/;
  if (re.test(w)) {
    const fp = re.exec(w);
    if (mgr0.test(fp[1])) w = w.replace(/.$/, '');
  } else if (re2.test(w)) {
    const fp = re2.exec(w);
    stemPart = fp[1];
    if (sV.test(stemPart)) {
      w = stemPart;
      re2 = /(at|bl|iz)$/; re3 = new RegExp('([^aeiouylsz])\\1$'); re4 = new RegExp('^' + C + v + '[^aeiouwxy]$');
      if (re2.test(w)) w += 'e';
      else if (re3.test(w)) w = w.replace(/.$/, '');
      else if (re4.test(w)) w += 'e';
    }
  }
  re = /^(.+?)y$/;
  if (re.test(w)) {
    const fp = re.exec(w);
    if (sV.test(fp[1])) w = fp[1] + 'i';
  }
  re = /^(.+?)(ational|tional|enci|anci|izer|bli|alli|entli|eli|ousli|ization|ation|ator|alism|iveness|fulness|ousness|aliti|iviti|biliti|logi)$/;
  if (re.test(w)) {
    const fp = re.exec(w);
    if (mgr0.test(fp[1])) w = fp[1] + step2list[fp[2]];
  }
  re = /^(.+?)(icate|ative|alize|iciti|ical|ful|ness)$/;
  if (re.test(w)) {
    const fp = re.exec(w);
    if (mgr0.test(fp[1])) w = fp[1] + step3list[fp[2]];
  }
  re = /^(.+?)(al|ance|ence|er|ic|able|ible|ant|ement|ment|ent|ou|ism|ate|iti|ous|ive|ize)$/; re2 = /^(.+?)(s|t)(ion)$/;
  if (re.test(w)) {
    const fp = re.exec(w);
    if (mgr1.test(fp[1])) w = fp[1];
  } else if (re2.test(w)) {
    const fp = re2.exec(w);
    if (mgr1.test(fp[1] + fp[2])) w = fp[1] + fp[2];
  }
  re = /^(.+?)e$/;
  if (re.test(w)) {
    const fp = re.exec(w);
    stemPart = fp[1];
    re2 = new RegExp('^' + C + v + '[^aeiouwxy]$');
    if (mgr1.test(stemPart) || (meq1.test(stemPart) && !re2.test(stemPart))) w = stemPart;
  }
  if (/ll$/.test(w) && mgr1.test(w)) w = w.replace(/.$/, '');
  if (firstch === 'y') w = 'y' + w.slice(1);
  return w;
}

function tokenize(text) {
  const out = [];
  const words = String(text).toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').match(/[a-z0-9]+/g) || [];
  for (const w of words) {
    if (STOPWORDS.has(w) || (w.length < 2 && !/\d/.test(w))) continue;
    out.push(stem(w));
  }
  return out;
}

module.exports = { tokenize, stem, STOPWORDS };
