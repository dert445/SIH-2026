require('dotenv').config();
const express = require('express');
const cors = require('cors');

const patientsRoutes = require('./routes/patients');
const screeningRoutes = require('./routes/screening');

const app = express();
app.use(cors());
app.use(express.json());

app.get('/api/health', (req, res) => res.json({ status: 'ok' }));

app.use('/api/patients', patientsRoutes);
app.use('/api/screening', screeningRoutes);

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => console.log(`Server running on port ${PORT}`));
