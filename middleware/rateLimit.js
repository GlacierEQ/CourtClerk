// Rate limits. Signed-in users are keyed by account (so a shared office IP is not
// punished for one heavy user); everyone else by IP (IPv6 collapsed to its /56).
const { rateLimit, ipKeyGenerator } = require('express-rate-limit');

const keyByUser = req => (req.user ? `user:${req.user.id}` : `ip:${ipKeyGenerator(req.ip)}`);

const wantsJson = req => req.xhr || (req.get('accept') || '').includes('application/json') || req.is('application/json');

function limiter({ windowMs, limit, message, keyGenerator = keyByUser, ...rest }) {
  return rateLimit({
    windowMs,
    limit,
    keyGenerator,
    standardHeaders: 'draft-8',
    legacyHeaders: false,
    handler: (req, res, next, options) => {
      const retryAfter = Math.ceil(options.windowMs / 1000);
      if (wantsJson(req)) return res.status(options.statusCode).json({ error: message, retryAfterSeconds: retryAfter });
      req.flash('error_msg', message);
      return res.redirect(req.get('Referrer') || '/');
    },
    ...rest
  });
}

module.exports = {
  // Every dynamic request (static assets are served before this runs).
  globalLimiter: limiter({
    windowMs: 5 * 60 * 1000,
    limit: 300,
    message: 'Too many requests. Please slow down and try again in a few minutes.'
  }),

  // Login brute-force protection, keyed by IP. Passport answers both outcomes with a
  // redirect, so only a redirect to the dashboard counts as a success (and is not counted).
  loginLimiter: limiter({
    windowMs: 15 * 60 * 1000,
    limit: 10,
    keyGenerator: req => `ip:${ipKeyGenerator(req.ip)}`,
    skipSuccessfulRequests: true,
    requestWasSuccessful: (req, res) => res.get('Location') === '/dashboard',
    message: 'Too many sign-in attempts. Please wait 15 minutes and try again.'
  }),

  // Account-creation spam protection, keyed by IP.
  registerLimiter: limiter({
    windowMs: 60 * 60 * 1000,
    limit: 10,
    keyGenerator: req => `ip:${ipKeyGenerator(req.ip)}`,
    message: 'Too many accounts created from this network. Please try again in an hour.'
  }),

  // Gemini-backed endpoints: a burst limit and a daily budget per user.
  aiBurstLimiter: limiter({
    windowMs: 60 * 1000,
    limit: 6,
    message: 'You are sending questions too quickly. Please wait a minute.'
  }),
  aiDailyLimiter: limiter({
    windowMs: 24 * 60 * 60 * 1000,
    limit: 100,
    message: 'You have reached today’s limit of 100 AI requests. It resets in 24 hours.'
  })
};
