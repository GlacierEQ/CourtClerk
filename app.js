require('dotenv').config();
const express = require('express');
const path = require('path');
const mongoose = require('mongoose');
const expressLayouts = require('express-ejs-layouts');
const session = require('express-session');
const MongoStore = require('connect-mongo');
const passport = require('passport');
const flash = require('connect-flash');
const methodOverride = require('method-override');
const { globalLimiter } = require('./middleware/rateLimit');
const { Chat } = require('./models/Chat');

// Initialize Express
const app = express();
const PORT = process.env.PORT || 3000;
const MONGODB_URI = process.env.MONGODB_URI || 'mongodb://localhost:27017/legal-ai-chat';

if (!process.env.SESSION_SECRET) {
  console.warn('WARNING: SESSION_SECRET is not set; sessions are signed with an insecure default.');
}

// Behind Render's proxy: needed for correct client IPs (rate limiting) and secure cookies.
app.set('trust proxy', 1);
app.get('/__ip', (req, res) => res.json({ ip: req.ip, chain: req.headers['x-forwarded-for'] }));


// Socket.io setup
const http = require('http').Server(app);
const io = require('socket.io')(http);
app.set('io', io);

// Passport config
require('./config/passport')(passport);

// Connect to MongoDB
mongoose.connect(MONGODB_URI)
  .then(() => console.log('MongoDB connected'))
  .catch(err => console.log('MongoDB connection error:', err));

// EJS setup
app.use(expressLayouts);
app.set('view engine', 'ejs');
app.set('views', path.join(__dirname, 'views'));
app.set('layout', 'layouts/main');

// Body parser
app.use(express.urlencoded({ extended: false, limit: '100kb' }));
app.use(express.json({ limit: '100kb' }));

// Method override
app.use(methodOverride('_method'));

// Static folders: site assets and the official statute PDFs the answers cite.
app.use(express.static(path.join(__dirname, 'public')));
app.use('/library', express.static(path.join(__dirname, 'docs'), { maxAge: '7d' }));

app.use(globalLimiter);

// Express session (shared with socket.io below)
const sessionMiddleware = session({
  secret: process.env.SESSION_SECRET || 'secret',
  resave: false,
  saveUninitialized: false,
  store: MongoStore.create({ mongoUrl: MONGODB_URI }),
  cookie: {
    maxAge: 1000 * 60 * 60 * 24, // 1 day
    httpOnly: true,
    sameSite: 'lax',
    secure: process.env.NODE_ENV === 'production'
  }
});
app.use(sessionMiddleware);

// Passport middleware
app.use(passport.initialize());
app.use(passport.session());

// Connect flash
app.use(flash());

// Global variables
app.use((req, res, next) => {
  res.locals.success_msg = req.flash('success_msg');
  res.locals.error_msg = req.flash('error_msg');
  res.locals.error = req.flash('error');
  res.locals.user = req.user || null;
  next();
});

// Socket.io: only signed-in users may connect, and only to chats they belong to.
// Messages are written through POST /chats/:id/message, which emits to the chat room.
const onlyForHandshake = middleware => (req, res, next) => (req._query.sid === undefined ? middleware(req, res, next) : next());
io.engine.use(onlyForHandshake(sessionMiddleware));
io.engine.use(onlyForHandshake(passport.session()));
io.engine.use(onlyForHandshake((req, res, next) => {
  if (req.user) return next();
  res.writeHead(401);
  res.end();
}));

io.on('connection', socket => {
  const user = socket.request.user;
  socket.on('joinChat', async chatId => {
    try {
      if (typeof chatId !== 'string' || !/^[0-9a-fA-F]{24}$/.test(chatId)) return;
      const chat = await Chat.findById(chatId).select('user participants');
      if (chat && chat.hasMember(user.id)) socket.join(`chat:${chatId}`);
    } catch (err) {
      console.error('joinChat failed:', err.message);
    }
  });
});

// Routes
app.use('/', require('./routes/index'));
app.use('/users', require('./routes/users'));
app.use('/chats', require('./routes/chats'));
app.use('/community', require('./routes/community'));
app.use('/summarization', require('./routes/summarization'));

// Error handling middleware
app.use((err, req, res, next) => {
  console.error(err.stack);
  res.status(500).render('error', {
    layout: 'layouts/main',
    user: req.user || null,
    error: process.env.NODE_ENV === 'production' ? 'Something went wrong!' : err.message || 'Something went wrong!',
    status: 500
  });
});

app.use((req, res) => {
  res.status(404).render('error', {
    layout: 'layouts/main',
    user: req.user || null,
    error: 'Page not found',
    status: 404
  });
});

http.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
  // Load the legal index (and embedding model) now so the first question does not pay for it.
  setImmediate(() => {
    require('./rag').warmup().catch(err => console.error('[rag] index not loaded:', err.message));
  });
});
