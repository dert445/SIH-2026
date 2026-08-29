const express = require('express');
const router = express.Router();
const { listPatients, getPatient, createPatient } = require('../controllers/patientsController');

router.get('/', listPatients);
router.get('/:id', getPatient);
router.post('/', createPatient);

module.exports = router;
