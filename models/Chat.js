const mongoose = require('mongoose');

// A statute provision the AI answer was grounded in (see rag/index.js).
const SourceSchema = new mongoose.Schema({
  n: Number,
  provision: String,
  label: String,
  heading: String,
  act: String,
  status: String,
  page: Number,
  url: String,
  excerpt: String,
  cited: Boolean
}, { _id: false });

const MessageSchema = new mongoose.Schema({
  sender: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'User',
    required: false // Can be null for AI messages
  },
  content: {
    type: String,
    required: true
  },
  sources: {
    type: [SourceSchema],
    default: undefined
  },
  timestamp: {
    type: Date,
    default: Date.now
  }
});

const ChatSchema = new mongoose.Schema({
  title: {
    type: String,
    required: true,
    trim: true
  },
  user: {
    type: mongoose.Schema.Types.ObjectId,
    ref: 'User',
    required: true,
    index: true // Add index for better query performance
  },
  isAIChat: {
    type: Boolean,
    default: true
  },
  participants: [{
    type: mongoose.Schema.Types.ObjectId,
    ref: 'User'
  }],
  messages: [MessageSchema],
  createdAt: {
    type: Date,
    default: Date.now
  },
  updatedAt: {
    type: Date,
    default: Date.now
  }
});

// Update the updatedAt timestamp before saving
ChatSchema.pre('save', function(next) {
  this.updatedAt = Date.now();
  next();
});

// Owner or participant (client <-> lawyer chats are one shared document).
ChatSchema.methods.hasMember = function (userId) {
  const id = String(userId);
  return String(this.user) === id || (this.participants || []).some(p => String(p._id || p) === id);
};

ChatSchema.statics.forUser = function (userId) {
  return this.find({ $or: [{ user: userId }, { participants: userId }] }).sort({ updatedAt: -1 });
};

const Chat = mongoose.model('Chat', ChatSchema);

module.exports = { Chat, MessageSchema }; 