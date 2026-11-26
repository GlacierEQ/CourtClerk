const express = require('express');
const router = express.Router();
const { ensureAuthenticated } = require('../middleware/auth');
const { aiBurstLimiter, aiDailyLimiter } = require('../middleware/rateLimit');
const { Chat } = require('../models/Chat');
const rag = require('../rag');
const { renderMarkdown } = require('../utils/markdown');

const MAX_MESSAGE_LENGTH = 4000;
const isObjectId = id => /^[0-9a-fA-F]{24}$/.test(id);

// Loads the chat into req.chat if the signed-in user may see it.
async function loadChat(req, res, next) {
  const wantsJson = req.method !== 'GET';
  const fail = (status, msg) => {
    if (wantsJson) return res.status(status).json({ error: msg });
    req.flash('error_msg', msg);
    return res.redirect('/dashboard');
  };
  try {
    if (!isObjectId(req.params.id)) return fail(400, 'Invalid chat ID');
    const chat = await Chat.findById(req.params.id);
    if (!chat || !chat.hasMember(req.user.id)) return fail(404, 'Chat not found');
    req.chat = chat;
    next();
  } catch (err) {
    next(err);
  }
}

function toView(message, userId) {
  const mine = message.sender && String(message.sender._id || message.sender) === String(userId);
  return {
    mine,
    isAI: !message.sender,
    senderName: message.sender && message.sender.name,
    senderPicture: message.sender && message.sender.profilePicture,
    content: message.content,
    // AI and human text is Markdown; the renderer sanitises it.
    html: renderMarkdown(message.content, { citations: !message.sender }),
    sources: message.sources || [],
    timestamp: message.timestamp
  };
}

// The same partial renders history and new messages, so both look identical.
const renderMessage = (app, m) =>
  new Promise((resolve, reject) => app.render('partials/message', { m }, (err, html) => (err ? reject(err) : resolve(html))));

// Get all chats
router.get('/', ensureAuthenticated, async (req, res) => {
  try {
    const chats = await Chat.forUser(req.user.id);
    res.render('chats/index', { user: req.user, chats });
  } catch (err) {
    console.error('Error fetching chats:', err);
    req.flash('error_msg', 'An error occurred while fetching chats');
    res.redirect('/dashboard');
  }
});

// Create new chat
router.get('/new', ensureAuthenticated, async (req, res) => {
  try {
    const newChat = await new Chat({
      title: 'New Chat',
      user: req.user.id,
      isAIChat: true,
      messages: [],
      participants: [req.user.id]
    }).save();
    res.redirect(`/chats/${newChat._id}`);
  } catch (err) {
    console.error('Error creating new chat:', err);
    req.flash('error_msg', 'An error occurred while creating a new chat');
    res.redirect('/dashboard');
  }
});

// Get single chat
router.get('/:id', ensureAuthenticated, loadChat, async (req, res) => {
  try {
    await req.chat.populate([
      { path: 'messages.sender', select: 'name profilePicture userType' },
      { path: 'participants', select: 'name profilePicture userType' }
    ]);
    const chats = await Chat.forUser(req.user.id);
    const counterpart = req.chat.isAIChat ? null : req.chat.participants.find(p => String(p._id) !== String(req.user.id));
    res.render('chats/chat', {
      user: req.user,
      chat: req.chat,
      chats,
      counterpart,
      messages: req.chat.messages.map(m => toView(m, req.user.id))
    });
  } catch (err) {
    console.error('Error fetching chat:', err);
    req.flash('error_msg', 'An error occurred while loading the chat');
    res.redirect('/dashboard');
  }
});

// Update chat title
router.put('/:id/title', ensureAuthenticated, loadChat, async (req, res) => {
  try {
    const title = String(req.body.title || '').trim().slice(0, 120);
    if (!title) return res.status(400).json({ error: 'Title cannot be empty' });
    req.chat.title = title;
    await req.chat.save();
    res.json({ success: true, title });
  } catch (err) {
    console.error('Error updating chat title:', err);
    res.status(500).json({ error: 'An error occurred while updating the chat title' });
  }
});

// Delete chat (owner only)
router.delete('/:id', ensureAuthenticated, loadChat, async (req, res) => {
  try {
    if (String(req.chat.user) !== String(req.user.id)) {
      req.flash('error_msg', 'Only the person who started this chat can delete it');
      return res.redirect(`/chats/${req.chat.id}`);
    }
    await Chat.deleteOne({ _id: req.chat._id });
    req.flash('success_msg', 'Chat deleted');
    res.redirect('/dashboard');
  } catch (err) {
    console.error('Error deleting chat:', err);
    req.flash('error_msg', 'An error occurred while deleting the chat');
    res.redirect('/dashboard');
  }
});

// AI limits apply to AI chats only; client <-> lawyer messages are not metered.
const meterAI = (req, res, next) => (req.chat.isAIChat ? aiBurstLimiter(req, res, err => (err ? next(err) : aiDailyLimiter(req, res, next))) : next());

// Send a message (AI chats get a grounded answer; lawyer chats are relayed live)
router.post('/:id/message', ensureAuthenticated, loadChat, meterAI, async (req, res) => {
  const message = String(req.body.message || '').trim();
  if (!message) return res.status(400).json({ error: 'Message cannot be empty' });
  if (message.length > MAX_MESSAGE_LENGTH) {
    return res.status(400).json({ error: `Message is too long (max ${MAX_MESSAGE_LENGTH} characters)` });
  }

  const chat = req.chat;
  const userMessage = { sender: req.user.id, content: message, timestamp: new Date() };

  try {
    if (!chat.isAIChat) {
      chat.messages.push(userMessage);
      await chat.save();
      const saved = chat.messages[chat.messages.length - 1];
      const mine = toView(saved, req.user.id);
      // Everyone else in the room sees it as an incoming message from this user.
      const theirs = { ...mine, mine: false, senderName: req.user.name, senderPicture: req.user.profilePicture };
      req.app.get('io').to(`chat:${chat.id}`).emit('message', {
        chatId: chat.id,
        senderId: String(req.user.id),
        html: await renderMessage(req.app, theirs)
      });
      return res.json({ success: true, userMessageHtml: await renderMessage(req.app, mine) });
    }

    const history = chat.messages.slice(-6).map(m => ({ role: m.sender ? 'user' : 'assistant', content: m.content }));
    const result = await rag.answer(message, { history });

    chat.messages.push(userMessage);
    chat.messages.push({ sender: null, content: result.answer, sources: result.sources, timestamp: new Date() });
    if (chat.title === 'New Chat') chat.title = message.length > 60 ? `${message.slice(0, 57).trim()}…` : message;
    await chat.save();

    res.json({
      success: true,
      title: chat.title,
      userMessageHtml: await renderMessage(req.app, toView(chat.messages[chat.messages.length - 2], req.user.id)),
      aiMessageHtml: await renderMessage(req.app, toView(chat.messages[chat.messages.length - 1], req.user.id)),
      timings: result.timings
    });
  } catch (err) {
    console.error('Error sending message:', err);
    const busy = /429|RESOURCE_EXHAUSTED|503|UNAVAILABLE/i.test(String(err && err.message));
    res.status(busy ? 503 : 500).json({
      error: busy ? 'The AI service is busy right now. Please try again in a minute.' : 'An error occurred while sending the message'
    });
  }
});

// Clear chat messages (owner only)
router.post('/:id/clear', ensureAuthenticated, loadChat, async (req, res) => {
  try {
    if (String(req.chat.user) !== String(req.user.id)) return res.status(403).json({ error: 'Only the chat owner can clear it' });
    req.chat.messages = [];
    await req.chat.save();
    res.json({ success: true });
  } catch (err) {
    console.error('Error clearing chat:', err);
    res.status(500).json({ error: 'An error occurred while clearing the chat' });
  }
});

module.exports = router;
