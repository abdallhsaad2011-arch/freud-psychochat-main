const express = require('express');
const http = require('http');
const socketIo = require('socket.io');
const path = require('path');
const Sentiment = require('sentiment');
const mongoose = require('mongoose');
const dotenv = require('dotenv');
const { GoogleGenerativeAI } = require('@google/generative-ai');
const { PeerServer } = require('peer');
const nodemailer = require('nodemailer');
const { HfInference } = require('@huggingface/inference');
const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const compression = require('compression');
const helmet = require('helmet');
const rateLimit = require('express-rate-limit');

dotenv.config();

const app = express();
const server = http.createServer(app);
const io = socketIo(server);
const sentiment = new Sentiment();

// PeerJS server
const peerServer = PeerServer({ port: 9000, path: '/peerjs' });

app.use(helmet({
    contentSecurityPolicy: {
        directives: {
            defaultSrc: ["'self'"],
            scriptSrc: ["'self'", "'unsafe-inline'", "https://cdn.jsdelivr.net", "https://unpkg.com", "https://www.youtube.com"],
            styleSrc: ["'self'", "'unsafe-inline'"],
            imgSrc: ["'self'", "data:", "https://images.unsplash.com", "https://img.youtube.com"],
            connectSrc: ["'self'", "https://api-inference.huggingface.co", "https://www.googleapis.com"]
        }
    }
}));
app.use(compression());
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ extended: true, limit: '10mb' }));
app.use(express.static(path.join(__dirname, '/'), { maxAge: '1d' }));

const limiter = rateLimit({ windowMs: 15 * 60 * 1000, max: 100 });
app.use('/api/', limiter);

// ========== Google Gemini API ==========
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const model = genAI.getGenerativeModel({ model: "gemini-pro" });

// ========== Hugging Face API ==========
const hf = new HfInference(process.env.HF_TOKEN);
const ARABIC_SENTIMENT_MODEL = 'CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment';

// ========== MongoDB ==========
mongoose.connect(process.env.MONGODB_URI, {
    serverSelectionTimeoutMS: 5000,
    socketTimeoutMS: 45000
})
    .then(() => console.log('✅ متصل بقاعدة البيانات'))
    .catch(err => console.error('❌ خطأ في الاتصال بقاعدة البيانات:', err));

// ========== نماذج MongoDB ==========
const UserSchema = new mongoose.Schema({
    realName: String,
    nickName: { type: String, unique: true, index: true },
    email: { type: String, unique: true, sparse: true, index: true },
    password: { type: String, select: false },
    verified: { type: Boolean, default: false },
    verificationCode: String,
    verificationExpires: Date,
    isNewUser: { type: Boolean, default: true },
    mood: { type: String, default: 'neutral', index: true },
    xp: { type: Number, default: 0, index: true },
    level: { type: Number, default: 1 },
    room: String,
    joinTime: { type: Date, default: Date.now, index: true },
    lastSeen: Date,
    sentimentScore: { type: Number, default: 0 },
    messagesCount: { type: Number, default: 0 },
    badges: { type: [String], default: [] },
    dailyHappy: String,
    dailySad: String,
    dailyChallengeCompleted: { type: Boolean, default: false },
    weeklyChallengeCompleted: { type: Boolean, default: false },
    blockedUsers: [{ type: String, index: true }],
    isBlocked: { type: Boolean, default: false },
    dndMode: { type: Boolean, default: false },
    dndUntil: Date,
    lastCBTStep: { type: Number, default: 0 }
});

const MessageSchema = new mongoose.Schema({
    room: { type: String, index: true },
    nickName: { type: String, index: true },
    msg: String,
    timestamp: { type: Date, default: Date.now, index: true },
    mood: String,
    sentiment: Number,
    deepSentiment: { type: Object, default: {} },
    isVoice: { type: Boolean, default: false },
    voiceUrl: String,
    deleted: { type: Boolean, default: false, index: true },
    deletedBy: String
});
MessageSchema.index({ timestamp: -1 });

const QuestionSchema = new mongoose.Schema({
    question: String,
    date: { type: Date, default: Date.now, index: true },
    answers: [{ nickName: String, answer: String, timestamp: { type: Date, default: Date.now } }]
});

const TestResultSchema = new mongoose.Schema({
    nickName: { type: String, index: true },
    testType: String,
    answers: Array,
    score: Number,
    interpretation: String,
    date: { type: Date, default: Date.now, index: true }
});

const ChallengeSchema = new mongoose.Schema({
    name: String,
    description: String,
    type: { type: String, enum: ['daily', 'weekly'], index: true },
    xpReward: Number,
    badgeReward: String,
    date: { type: Date, default: Date.now, index: true },
    completedBy: [{ nickName: String, completedAt: Date }]
});

const GiftSchema = new mongoose.Schema({
    from: { type: String, index: true },
    to: { type: String, index: true },
    type: String,
    message: String,
    date: { type: Date, default: Date.now, index: true },
    read: { type: Boolean, default: false }
});

const SecretSchema = new mongoose.Schema({
    nickName: { type: String, index: true },
    secret: String,
    timestamp: { type: Date, default: Date.now, index: true },
    read: { type: Boolean, default: false }
});

const RoomVisitSchema = new mongoose.Schema({
    nickName: { type: String, index: true },
    room: { type: String, index: true },
    visitTime: { type: Date, default: Date.now, index: true }
});

const SessionSchema = new mongoose.Schema({
    token: { type: String, index: true },
    nickName: { type: String, index: true },
    createdAt: { type: Date, default: Date.now, expires: '7d' }
});

const EmergencyResourceSchema = new mongoose.Schema({
    country: { type: String, index: true },
    name: String,
    phone: String,
    website: String,
    description: String,
    isActive: { type: Boolean, default: true }
});

const User = mongoose.model('User', UserSchema);
const Message = mongoose.model('Message', MessageSchema);
const Question = mongoose.model('Question', QuestionSchema);
const TestResult = mongoose.model('TestResult', TestResultSchema);
const Challenge = mongoose.model('Challenge', ChallengeSchema);
const Gift = mongoose.model('Gift', GiftSchema);
const Secret = mongoose.model('Secret', SecretSchema);
const RoomVisit = mongoose.model('RoomVisit', RoomVisitSchema);
const Session = mongoose.model('Session', SessionSchema);
const EmergencyResource = mongoose.model('EmergencyResource', EmergencyResourceSchema);

// ========== المتغيرات المؤقتة ==========
let onlineUsers = {};
let rooms = ['General', 'PsychRoom1', 'PsychRoom2', 'Confessions', 'Debate', 'Secrets'];
let roomPasswords = { 'Secrets': 'secret123' };
let dailyChallenges = [], weeklyChallenges = [];

const supportGroups = [
    { id: 'anxiety', name: '😰 مجموعة القلق', description: 'دعم لمواجهة القلق والتوتر' },
    { id: 'depression', name: '😔 مجموعة الاكتئاب', description: 'مساحة للتعبير عن الحزن والاكتئاب' },
    { id: 'relationships', name: '💔 مجموعة العلاقات', description: 'نصائح ودعم في العلاقات' },
    { id: 'addiction', name: '🧪 مجموعة الإدمان', description: 'دعم للمتعافين من الإدمان' }
];

// ========== الموارد الطارئة ==========
const defaultEmergencyResources = [
    { country: 'مصر', name: 'الخط الساخن للصحة النفسية', phone: '0800 888 888', description: 'دعم نفسي 24 ساعة' },
    { country: 'السعودية', name: 'مركز الأمل للصحة النفسية', phone: '9200 03330', description: 'دعم نفسي واستشارات' },
    { country: 'الإمارات', name: 'خط الدعم النفسي', phone: '800 4673', description: 'خدمة مجانية 24 ساعة' },
    { country: 'عالمي', name: 'BeFrienders Worldwide', phone: 'www.befrienders.org', description: 'شبكة دعم عالمية' }
];

async function initEmergencyResources() {
    for (const res of defaultEmergencyResources) {
        const existing = await EmergencyResource.findOne({ country: res.country, name: res.name });
        if (!existing) {
            await new EmergencyResource(res).save();
        }
    }
}
initEmergencyResources();

// ========== الشارات ==========
const BADGES = {
    first_message: { name: 'First Step', icon: '🎯', description: 'أول رسالة', condition: (user) => user.messagesCount >= 1 },
    newbie: { name: 'Newbie', icon: '🌱', description: '10 نقاط خبرة', condition: (user) => user.xp >= 10 },
    talker: { name: 'Talker', icon: '💬', description: '50 نقاط خبرة', condition: (user) => user.xp >= 50 },
    psych_explorer: { name: 'Psych Explorer', icon: '🧠', description: '100 نقاط خبرة', condition: (user) => user.xp >= 100 },
    freuds_disciple: { name: "Freud's Disciple", icon: '👑', description: '500 نقاط خبرة', condition: (user) => user.xp >= 500 },
    mood_master: { name: 'Mood Master', icon: '😌', description: '10 رسائل إيجابية متتالية', condition: (user) => user.consecutivePositive >= 10 }
};

async function awardBadges(user) {
    let newBadges = [];
    for (let [key, badge] of Object.entries(BADGES)) {
        if (!user.badges.includes(key) && badge.condition(user)) {
            user.badges.push(key);
            newBadges.push(badge);
        }
    }
    if (newBadges.length > 0) {
        await user.save();
        const socketId = Object.keys(onlineUsers).find(id => onlineUsers[id].nickName === user.nickName);
        if (socketId) io.to(socketId).emit('new badge', newBadges);
    }
    return newBadges;
}

function calculateLevel(xp) { return Math.floor(xp / 100) + 1; }

async function getDailyQuestion() {
    const today = new Date(); today.setHours(0, 0, 0, 0);
    let question = await Question.findOne({ date: { $gte: today } });
    if (!question) {
        const questions = ["ما هو شعورك اليوم؟", "ما أكثر شيء يسبب لك التوتر؟", "هل تشعر بالوحدة؟", "كيف كان نومك؟", "ما الذي تتمنى تغييره؟"];
        question = new Question({ question: questions[Math.floor(Math.random() * questions.length)], date: new Date() });
        await question.save();
    }
    return question;
}

async function initChallenges() {
    const today = new Date(); today.setHours(0, 0, 0, 0);
    let daily = await Challenge.findOne({ type: 'daily', date: { $gte: today } });
    if (!daily) {
        daily = new Challenge({ name: 'تحدي اليوم', description: 'أرسل 5 رسائل داعمة', type: 'daily', xpReward: 20, date: new Date() });
        await daily.save();
    }
    dailyChallenges = [daily];

    const weekStart = new Date(); weekStart.setDate(weekStart.getDate() - weekStart.getDay());
    let weekly = await Challenge.findOne({ type: 'weekly', date: { $gte: weekStart } });
    if (!weekly) {
        weekly = new Challenge({ name: 'تحدي الأسبوع', description: 'أجب على السؤال اليومي 5 مرات', type: 'weekly', xpReward: 100, badgeReward: 'weekly_champ', date: new Date() });
        await weekly.save();
    }
    weeklyChallenges = [weekly];
}
initChallenges();

function getOnlineUsersInRoom(room) {
    const users = [];
    for (let id in onlineUsers) {
        if (onlineUsers[id].room === room) {
            users.push({ nickName: onlineUsers[id].nickName, mood: onlineUsers[id].mood, avatar: onlineUsers[id].avatar, badges: onlineUsers[id].badges, level: onlineUsers[id].level });
        }
    }
    return users;
}

async function deepSentimentAnalysisArabic(text) {
    try {
        const result = await hf.textClassification({
            model: ARABIC_SENTIMENT_MODEL,
            inputs: text.substring(0, 500)
        });
        return { label: result[0].label.toUpperCase(), score: result[0].score };
    } catch (error) {
        const simple = sentiment.analyze(text);
        return { label: simple.score > 0 ? 'POSITIVE' : simple.score < 0 ? 'NEGATIVE' : 'NEUTRAL', score: Math.abs(simple.score) / 10 };
    }
}

async function predictDepressionRisk(user) {
    let risk = 0;
    const negativeMessages = await Message.find({ nickName: user.nickName, sentiment: { $lt: -1 } }).limit(50);
    risk += (negativeMessages.length / 50) * 30;
    const lastTest = await TestResult.findOne({ nickName: user.nickName, testType: 'depression' }).sort({ date: -1 });
    if (lastTest && lastTest.score > 2.5) risk += 40;
    return Math.min(risk, 100);
}

async function askFreudEmpathetic(question) {
    try {
        const result = await model.generateContent({ contents: [{ role: "user", parts: [{ text: `أنت دكتور فرويد، معالج نفسي متخصص. رد على السؤال التالي بطريقة داعمة ومتفهمة مع تقديم نصيحة عملية. السؤال: ${question}` }] }] });
        return result.response.text();
    } catch { return "عذرًا، أنا مشغول الآن. حاول مرة أخرى لاحقًا."; }
}

function getExerciseByMood(mood) {
    const exercises = {
        happy: "تمرين: شارك فرحتك مع شخص قريب، أو اكتب ثلاثة أشياء تشعر بالامتنان لها.",
        sad: "تمرين التنفس العميق: خذ شهيقًا لـ4 ثوانٍ، احبس 4، أخرج 4. كرر 5 مرات.",
        neutral: "تمرين التأمل: اجلس في مكان هادئ وركز على تنفسك لمدة 5 دقائق."
    };
    return exercises[mood] || "تمرين التنفس العميق";
}

const sensitiveWords = ['انتحار', 'أقتل نفسي', 'لا أريد العيش', 'موت', 'أذى نفسي', 'kill myself', 'suicide'];
function hasSensitiveContent(text) { return sensitiveWords.some(word => text.toLowerCase().includes(word.toLowerCase())); }

async function sendVerificationEmail(email, code) {
    const transporter = nodemailer.createTransport({
        service: 'gmail',
        auth: { user: process.env.EMAIL_USER, pass: process.env.EMAIL_PASS }
    });
    await transporter.sendMail({
        from: `"Freud PsychoChat" <${process.env.EMAIL_USER}>`,
        to: email,
        subject: '🔐 كود التحقق',
        html: `<h2>🧠 Freud PsychoChat</h2><p>كود التحقق: <strong>${code}</strong></p><p>صالح لمدة 10 دقائق.</p>`
    });
}

// ========== API Routes ==========
app.post('/api/register', async (req, res) => {
    const { realName, nickName, email, password } = req.body;
    if (!realName || !nickName || !email || !password) return res.status(400).json({ error: 'جميع الحقول مطلوبة' });
    const existing = await User.findOne({ $or: [{ nickName }, { email }] });
    if (existing) return res.status(400).json({ error: 'الاسم أو البريد موجود بالفعل' });
    const hashed = await bcrypt.hash(password, 10);
    const code = Math.floor(100000 + Math.random() * 900000).toString();
    const user = new User({ realName, nickName, email, password: hashed, verificationCode: code, verificationExpires: new Date(Date.now() + 10 * 60000) });
    await user.save();
    await sendVerificationEmail(email, code);
    res.json({ success: true });
});

app.post('/api/verify-email', async (req, res) => {
    const { email, code } = req.body;
    const user = await User.findOne({ email, verificationCode: code, verificationExpires: { $gt: new Date() } });
    if (!user) return res.status(400).json({ error: 'كود غير صالح' });
    user.verified = true; user.verificationCode = null; user.verificationExpires = null;
    await user.save();
    res.json({ success: true });
});

app.post('/api/login', async (req, res) => {
    const { nickName, password } = req.body;
    const user = await User.findOne({ nickName }).select('+password');
    if (!user) return res.status(401).json({ error: 'بيانات غير صحيحة' });
    const valid = await bcrypt.compare(password, user.password);
    if (!valid) return res.status(401).json({ error: 'بيانات غير صحيحة' });
    if (!user.verified) return res.status(401).json({ error: 'يرجى تفعيل الحساب عبر البريد' });
    const token = jwt.sign({ nickName: user.nickName }, process.env.JWT_SECRET, { expiresIn: '7d' });
    await new Session({ token, nickName: user.nickName }).save();
    res.json({ success: true, token, nickName: user.nickName });
});

app.get('/api/emergency-resources', async (req, res) => {
    const { country } = req.query;
    let query = { isActive: true };
    if (country) query.country = country;
    const resources = await EmergencyResource.find(query).sort({ country: 1 });
    res.json(resources);
});

app.get('/leaderboard', async (req, res) => {
    const users = await User.find().sort({ xp: -1 }).limit(10);
    res.json(users.map(u => ({ nickName: u.nickName, xp: u.xp, badges: u.badges, level: u.level })));
});

app.post('/api/test-result', async (req, res) => {
    const { nickName, testType, answers, score, interpretation } = req.body;
    await new TestResult({ nickName, testType, answers, score, interpretation }).save();
    res.json({ success: true });
});

app.get('/api/test-results/:nickName', async (req, res) => {
    const results = await TestResult.find({ nickName: req.params.nickName }).sort({ date: -1 });
    res.json(results);
});

app.post('/api/send-gift', async (req, res) => {
    const { from, to, type, message } = req.body;
    const gift = new Gift({ from, to, type, message });
    await gift.save();
    const target = Object.values(onlineUsers).find(u => u.nickName === to);
    if (target) io.to(target.socketId).emit('new gift', { from, type, message });
    res.json({ success: true });
});

app.get('/api/gifts/:nickName', async (req, res) => {
    const gifts = await Gift.find({ to: req.params.nickName, read: false });
    res.json(gifts);
});

app.post('/api/gifts/read/:id', async (req, res) => {
    await Gift.findByIdAndUpdate(req.params.id, { read: true });
    res.json({ success: true });
});

app.post('/api/block-user', async (req, res) => {
    const { blockerNick, blockedNick } = req.body;
    const token = req.headers.authorization?.split(' ')[1];
    if (!token) return res.status(401).json({ error: 'Unauthorized' });
    try {
        const decoded = jwt.verify(token, process.env.JWT_SECRET);
        if (decoded.nickName !== blockerNick) return res.status(403).json({ error: 'Forbidden' });
        const blocker = await User.findOne({ nickName: blockerNick });
        const blocked = await User.findOne({ nickName: blockedNick });
        if (!blocker || !blocked) return res.status(404).json({ error: 'User not found' });
        if (!blocker.blockedUsers.includes(blockedNick)) {
            blocker.blockedUsers.push(blockedNick);
            await blocker.save();
        }
        res.json({ success: true });
    } catch { res.status(401).json({ error: 'Invalid token' }); }
});

app.post('/api/unblock-user', async (req, res) => {
    const { blockerNick, blockedNick } = req.body;
    const token = req.headers.authorization?.split(' ')[1];
    if (!token) return res.status(401).json({ error: 'Unauthorized' });
    try {
        const decoded = jwt.verify(token, process.env.JWT_SECRET);
        if (decoded.nickName !== blockerNick) return res.status(403).json({ error: 'Forbidden' });
        const blocker = await User.findOne({ nickName: blockerNick });
        if (blocker) {
            blocker.blockedUsers = blocker.blockedUsers.filter(n => n !== blockedNick);
            await blocker.save();
        }
        res.json({ success: true });
    } catch { res.status(401).json({ error: 'Invalid token' }); }
});

app.post('/api/delete-message', async (req, res) => {
    const { messageId, nickName, room } = req.body;
    const token = req.headers.authorization?.split(' ')[1];
    if (!token) return res.status(401).json({ error: 'Unauthorized' });
    try {
        const decoded = jwt.verify(token, process.env.JWT_SECRET);
        const message = await Message.findById(messageId);
        if (!message) return res.status(404).json({ error: 'Message not found' });
        if (message.nickName === decoded.nickName) {
            message.deleted = true;
            message.deletedBy = decoded.nickName;
            await message.save();
            io.to(room).emit('message deleted', { messageId, deletedBy: decoded.nickName });
            res.json({ success: true });
        } else {
            res.status(403).json({ error: 'Forbidden' });
        }
    } catch { res.status(401).json({ error: 'Invalid token' }); }
});

app.get('/api/youtube-search', async (req, res) => {
    const { q } = req.query;
    if (!q) return res.status(400).json({ error: 'Query required' });
    try {
        const apiKey = process.env.YOUTUBE_API_KEY;
        if (!apiKey) return res.json({ items: [] });
        const response = await fetch(`https://www.googleapis.com/youtube/v3/search?part=snippet&q=${encodeURIComponent(q)}&type=video&maxResults=5&key=${apiKey}`);
        const data = await response.json();
        res.json(data);
    } catch (error) {
        res.status(500).json({ error: 'Search failed' });
    }
});

// ========== استقبال أوامر الأدمن ==========
const adminNamespace = io.of('/admin');

adminNamespace.on('connection', (socket) => {
    console.log('اتصال من موقع الأدمن:', socket.id);
    
    socket.on('authenticate', (token) => {
        if (token === process.env.ADMIN_TOKEN) {
            socket.emit('authenticated', true);
        } else {
            socket.emit('authenticated', false);
        }
    });
    
    socket.on('admin-action', async (data) => {
        const { action, target, value, room } = data;
        
        switch (action) {
            case 'block-user':
                await User.updateOne({ nickName: target }, { isBlocked: true });
                for (let id in onlineUsers) {
                    if (onlineUsers[id].nickName === target) {
                        io.to(id).emit('blocked', { message: 'تم حظر حسابك من قبل المشرف' });
                        break;
                    }
                }
                break;
                
            case 'unblock-user':
                await User.updateOne({ nickName: target }, { isBlocked: false });
                break;
                
            case 'kick-user':
                for (let id in onlineUsers) {
                    if (onlineUsers[id].nickName === target) {
                        io.to(id).emit('kicked', { message: 'تم طردك من قبل المشرف' });
                        const socketToKick = io.sockets.sockets.get(id);
                        if (socketToKick) socketToKick.disconnect();
                        break;
                    }
                }
                break;
                
            case 'broadcast':
                io.emit('chat message', {
                    nickName: '📢 إعلان من المشرف',
                    msg: value,
                    timestamp: new Date().toLocaleTimeString()
                });
                break;
                
            case 'delete-message':
                await Message.updateOne({ _id: value }, { deleted: true, deletedBy: 'Admin' });
                io.emit('message deleted', { messageId: value, deletedBy: 'Admin' });
                break;
                
            case 'send-private':
                for (let id in onlineUsers) {
                    if (onlineUsers[id].nickName === target) {
                        io.to(id).emit('private message', {
                            from: 'Admin',
                            msg: value,
                            timestamp: new Date().toLocaleTimeString()
                        });
                        break;
                    }
                }
                break;
                
            case 'change-question':
                const newQuestion = value;
                io.emit('new daily question', newQuestion);
                const question = new Question({ question: newQuestion, date: new Date() });
                await question.save();
                break;
        }
    });
});

app.post('/api/admin-event', async (req, res) => {
    const { token, action, data } = req.body;
    if (token !== process.env.ADMIN_TOKEN) return res.status(401).json({ error: 'Unauthorized' });
    console.log(`حدث من الأدمن: ${action}`, data);
    res.json({ success: true });
});

// ========== Socket.io ==========
io.on('connection', (socket) => {
    console.log('مستخدم متصل:', socket.id);
    socket.emit('support groups list', supportGroups);
    socket.emit('daily challenges', dailyChallenges);
    socket.emit('weekly challenges', weeklyChallenges);

    socket.on('user login', async (data) => {
        const { token, room, password, supportGroup } = data;
        let user = null;
        if (token) {
            try {
                const decoded = jwt.verify(token, process.env.JWT_SECRET);
                user = await User.findOne({ nickName: decoded.nickName });
            } catch { }
        }
        if (!user) { socket.emit('login error', 'غير مصرح'); return; }

        if (roomPasswords[room] && roomPasswords[room] !== password) {
            socket.emit('login error', 'كلمة مرور الغرفة غير صحيحة');
            return;
        }

        const level = calculateLevel(user.xp);
        onlineUsers[socket.id] = {
            realName: user.realName, nickName: user.nickName, mood: user.mood,
            xp: user.xp, level, room, socketId: socket.id,
            avatar: user.nickName.charAt(0).toUpperCase(),
            badges: user.badges, supportGroup: null, isNewUser: user.isNewUser,
            consecutivePositive: 0, blockedUsers: user.blockedUsers || []
        };

        socket.join(room);
        if (room === 'Secrets') {
            await new RoomVisit({ nickName: user.nickName, room: 'Secrets' }).save();
        }

        io.to(room).emit('room users', getOnlineUsersInRoom(room));
        socket.to(room).emit('chat message', { nickName: 'System', msg: `${user.nickName} دخل الغرفة`, timestamp: new Date().toLocaleTimeString() });

        const q = await getDailyQuestion();
        socket.emit('daily question', q.question);

        if (user.isNewUser) {
            socket.emit('new user welcome', { message: '🔒 لا تقلق، لا أحد يعرفك. أنت هنا باسم وهمي، تستطيع التحدث بحرية.' });
            user.isNewUser = false;
            await user.save();
            onlineUsers[socket.id].isNewUser = false;
        }
        socket.emit('daily emotional questions');

        const emergencyResources = await EmergencyResource.find({ isActive: true }).limit(5);
        socket.emit('emergency resources', emergencyResources);
    });

    socket.on('daily emotional answers', async (data) => {
        const user = onlineUsers[socket.id];
        if (!user) return;
        const db = await User.findOne({ nickName: user.nickName });
        if (db) { db.dailyHappy = data.happy || ''; db.dailySad = data.sad || ''; await db.save(); }
        socket.emit('emotional answers saved', {});
    });

    socket.on('chat message', async (data) => {
        const onlineUser = onlineUsers[socket.id];
        if (!onlineUser) return;
        const { msg, room } = data;

        const senderDb = await User.findOne({ nickName: onlineUser.nickName });
        if (senderDb && senderDb.isBlocked) {
            socket.emit('blocked', { message: 'حسابك محظور. لا يمكنك إرسال رسائل.' });
            return;
        }

        if (room === 'Secrets') {
            await new Secret({ nickName: onlineUser.nickName, secret: msg }).save();
            socket.emit('secret saved', { message: 'تم حفظ سرك. لن يراه سوى المشرف.' });
            return;
        }

        const deep = await deepSentimentAnalysisArabic(msg);
        let newMood = 'neutral';
        if (deep.label === 'POSITIVE') newMood = 'happy';
        else if (deep.label === 'NEGATIVE') newMood = 'sad';
        onlineUser.mood = newMood;
        onlineUser.xp += 1;
        if (newMood === 'happy') onlineUser.consecutivePositive = (onlineUser.consecutivePositive || 0) + 1;
        else onlineUser.consecutivePositive = 0;

        const userDb = await User.findOne({ nickName: onlineUser.nickName });
        if (userDb) {
            userDb.mood = newMood;
            userDb.lastSeen = new Date();
            userDb.xp += 1;
            userDb.messagesCount += 1;
            userDb.level = calculateLevel(userDb.xp);
            await awardBadges(userDb);
            onlineUser.badges = userDb.badges;
            onlineUser.xp = userDb.xp;
            onlineUser.level = userDb.level;
            await userDb.save();
        }

        const newMessage = new Message({ room, nickName: onlineUser.nickName, msg, mood: newMood, sentiment: deep.score, deepSentiment: deep });
        await newMessage.save();

        io.to(room).emit('chat message', {
            nickName: onlineUser.nickName, msg, timestamp: new Date().toLocaleTimeString(),
            mood: newMood, avatar: onlineUser.avatar, badges: onlineUser.badges, level: onlineUser.level,
            messageId: newMessage._id
        });
        io.to(room).emit('room users', getOnlineUsersInRoom(room));

        if (userDb && userDb.messagesCount % 10 === 0) {
            const risk = await predictDepressionRisk(userDb);
            if (risk > 70) socket.emit('depression warning', { risk });
        }
        if (hasSensitiveContent(msg)) socket.emit('crisis alert', {});

        if (msg.toLowerCase().includes('دكتور فرويد')) {
            const botResponse = await askFreudEmpathetic(msg);
            setTimeout(() => {
                io.to(room).emit('chat message', {
                    nickName: '🧠 دكتور فرويد', msg: botResponse, timestamp: new Date().toLocaleTimeString(), avatar: '🤖', level: 99
                });
            }, 1000);
        }
    });

    socket.on('start cbt', async () => {
        const user = onlineUsers[socket.id];
        if (!user) return;
        const db = await User.findOne({ nickName: user.nickName });
        const steps = ["ما هو الفكر السلبي الذي تشعر به الآن؟", "هل هناك دليل على صحة هذا الفكر؟", "ماذا يمكن أن تقول لصديق في موقف مشابه؟", "جرب أن تستبدل الفكر السلبي بفكر أكثر واقعية."];
        const step = steps[db.lastCBTStep % steps.length];
        db.lastCBTStep = (db.lastCBTStep + 1) % steps.length;
        await db.save();
        socket.emit('cbt step', step);
    });

    socket.on('get exercise', () => {
        const user = onlineUsers[socket.id];
        if (user) socket.emit('exercise suggestion', getExerciseByMood(user.mood));
    });

    socket.on('dream analysis', async (dream) => {
        const analysis = await askFreudEmpathetic(`حلل هذا الحلم: ${dream}`);
        socket.emit('dream analysis result', analysis);
    });

    socket.on('complete daily challenge', async () => {
        const user = onlineUsers[socket.id];
        if (!user) return;
        const db = await User.findOne({ nickName: user.nickName });
        if (!db || db.dailyChallengeCompleted) return;
        db.xp += dailyChallenges[0].xpReward;
        db.dailyChallengeCompleted = true;
        await db.save();
        user.xp = db.xp;
        user.level = calculateLevel(db.xp);
        socket.emit('challenge completed', { type: 'daily', xp: dailyChallenges[0].xpReward });
    });

    socket.on('complete weekly challenge', async () => {
        const user = onlineUsers[socket.id];
        if (!user) return;
        const db = await User.findOne({ nickName: user.nickName });
        if (!db || db.weeklyChallengeCompleted) return;
        db.xp += weeklyChallenges[0].xpReward;
        db.weeklyChallengeCompleted = true;
        if (weeklyChallenges[0].badgeReward) db.badges.push(weeklyChallenges[0].badgeReward);
        await db.save();
        user.xp = db.xp;
        user.level = calculateLevel(db.xp);
        user.badges = db.badges;
        socket.emit('challenge completed', { type: 'weekly', xp: weeklyChallenges[0].xpReward });
    });

    socket.on('change mood', async (newMood) => {
        if (onlineUsers[socket.id]) {
            onlineUsers[socket.id].mood = newMood;
            await User.updateOne({ nickName: onlineUsers[socket.id].nickName }, { $set: { mood: newMood } });
            io.to(onlineUsers[socket.id].room).emit('room users', getOnlineUsersInRoom(onlineUsers[socket.id].room));
        }
    });

    socket.on('daily answer', async (answer) => {
        const user = onlineUsers[socket.id];
        if (user) {
            user.xp += 5;
            const db = await User.findOne({ nickName: user.nickName });
            if (db) {
                db.xp += 5;
                db.level = calculateLevel(db.xp);
                await awardBadges(db);
                user.badges = db.badges;
                user.xp = db.xp;
                user.level = db.level;
                await db.save();
            }
            const q = await getDailyQuestion();
            q.answers.push({ nickName: user.nickName, answer });
            await q.save();
        }
    });

    socket.on('join support group', (groupId) => {
        const user = onlineUsers[socket.id];
        if (!user) return;
        const group = supportGroups.find(g => g.id === groupId);
        if (!group) return;
        if (user.supportGroup) {
            socket.leave(`support_${user.supportGroup}`);
            socket.to(`support_${user.supportGroup}`).emit('chat message', { nickName: 'System', msg: `${user.nickName} غادر المجموعة`, timestamp: new Date().toLocaleTimeString() });
        }
        user.supportGroup = group.id;
        socket.join(`support_${group.id}`);
        socket.emit('support group joined', { groupId: group.id, name: group.name, description: group.description });
        socket.to(`support_${group.id}`).emit('chat message', { nickName: 'System', msg: `${user.nickName} انضم إلى المجموعة`, timestamp: new Date().toLocaleTimeString() });
    });

    socket.on('get-socket-id', (nickName, callback) => {
        for (let id in onlineUsers) {
            if (onlineUsers[id].nickName === nickName) { callback(id); return; }
        }
        callback(null);
    });

    socket.on('disconnect', async () => {
        const user = onlineUsers[socket.id];
        if (user) {
            io.to(user.room).emit('chat message', { nickName: 'System', msg: `${user.nickName} غادر الغرفة`, timestamp: new Date().toLocaleTimeString() });
            if (user.supportGroup) io.to(`support_${user.supportGroup}`).emit('chat message', { nickName: 'System', msg: `${user.nickName} غادر المجموعة`, timestamp: new Date().toLocaleTimeString() });
            await User.updateOne({ nickName: user.nickName }, { $set: { lastSeen: new Date() } });
            delete onlineUsers[socket.id];
            io.to(user.room).emit('room users', getOnlineUsersInRoom(user.room));
        }
    });
});

const PORT = process.env.PORT || 3000;
server.listen(PORT, () => console.log(`🚀 الموقع الرئيسي شغال على http://localhost:${PORT}`));