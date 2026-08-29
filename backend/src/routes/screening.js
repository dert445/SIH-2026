const express = require('express');
const router = express.Router();
const { listScreeningsForPatient, createScreening } = require('../controllers/screeningsController');

router.get('/:patientId', listScreeningsForPatient);
router.post('/', createScreening);

module.exports = router;
