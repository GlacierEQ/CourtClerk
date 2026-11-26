const express = require('express');
const fs = require('fs');
const path = require('path');
const router = express.Router();
const { ensureAuthenticated } = require('../middleware/auth');
const { Chat } = require('../models/Chat');

// Corpus facts shown on the landing page, read once from the RAG index.
function corpusStats() {
  const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'docs', 'manifest.json'), 'utf8'));
  let provisions = 0;
  let pages = 0;
  let chunks = 0;
  try {
    const meta = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'rag', 'index', 'meta.json'), 'utf8'));
    chunks = meta.chunkCount;
    for (const d of meta.documents) {
      provisions += d.provisions;
      pages += d.pages;
    }
  } catch (err) {
    // Index not built yet; the page still renders without the counts.
  }
  const byCategory = {};
  for (const d of manifest.documents) (byCategory[d.category] = byCategory[d.category] || []).push(d);
  return { documents: manifest.documents.length, provisions, pages, chunks, byCategory };
}
let stats = null;

// Welcome Page
router.get('/', (req, res) => {
  if (req.isAuthenticated()) {
    return res.redirect('/dashboard');
  }
  stats = stats || corpusStats();
  res.render('welcome', { layout: false, user: null, stats });
});

// Dashboard
router.get('/dashboard', ensureAuthenticated, async (req, res) => {
  try {
    // Get user's chats (owned or shared with a lawyer/client)
    const chats = await Chat.forUser(req.user.id);

    res.render('dashboard', {
      user: req.user,
      chats
    });
  } catch (err) {
    console.error(err);
    req.flash('error_msg', 'An error occurred');
    res.redirect('/');
  }
});

// Contact Us Page
router.get('/contact', (req, res) => {
  if (!req.isAuthenticated()) {
    return res.redirect('/users/login');
  }
  
  res.render('contact', {
    user: req.user
  });
});

module.exports = router; 