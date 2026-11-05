const express = require('express');
const router = express.Router();
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const { ensureAuthenticated } = require('../middleware/auth');
const { aiBurstLimiter, aiDailyLimiter } = require('../middleware/rateLimit');
const { summarizeDocumentWithGemini } = require('../services/summarizerService');
const { renderMarkdown } = require('../utils/markdown');

// .doc (legacy binary Word) is not supported by mammoth, so only .docx is accepted.
const ALLOWED = new Set(['.pdf', '.docx', '.txt']);

// Multer setup for file uploads
const upload = multer({
  dest: 'uploads/',
  limits: { fileSize: 10 * 1024 * 1024 }, // 10 MB
  fileFilter: function (req, file, cb) {
    if (ALLOWED.has(path.extname(file.originalname).toLowerCase())) return cb(null, true);
    cb(new Error('Only PDF, Word (.docx) or text files are allowed.'));
  }
});

const render = (res, req, extra = {}) => res.render('summarization', { user: req.user, summary: null, error: null, ...extra });

async function extractText(file) {
  const ext = path.extname(file.originalname).toLowerCase();
  if (ext === '.txt') return fs.readFileSync(file.path, 'utf8');
  if (ext === '.pdf') {
    const pdfParse = require('pdf-parse');
    return (await pdfParse(fs.readFileSync(file.path))).text;
  }
  const mammoth = require('mammoth');
  return (await mammoth.extractRawText({ path: file.path })).value;
}

// GET summarization page
router.get('/', ensureAuthenticated, (req, res) => render(res, req));

// POST upload and summarize
router.post('/', ensureAuthenticated, aiBurstLimiter, aiDailyLimiter, (req, res) => {
  upload.single('docFile')(req, res, async uploadErr => {
    if (uploadErr) {
      const msg = uploadErr.code === 'LIMIT_FILE_SIZE' ? 'File is too large (max 10 MB).' : uploadErr.message;
      return render(res, req, { error: msg });
    }
    if (!req.file) return render(res, req, { error: 'No file uploaded.' });
    try {
      const text = (await extractText(req.file)).trim();
      if (!text) return render(res, req, { error: 'Could not extract text from file. Scanned PDFs without a text layer are not supported.' });
      const summary = await summarizeDocumentWithGemini(text);
      summary.html = renderMarkdown(summary.text);
      summary.fileName = req.file.originalname;
      render(res, req, { summary });
    } catch (err) {
      console.error(err);
      render(res, req, { error: 'Error summarizing document. Please try again.' });
    } finally {
      // Never keep uploaded documents on disk, whatever happened above.
      fs.promises.unlink(req.file.path).catch(() => {});
    }
  });
});

module.exports = router;
