// Sample first/last name pools by state, used only for generating
// realistic-looking demo patient names when importing the CSV dataset
// (which only ships anonymized patient_id codes like KOA_000001).
// Purely cosmetic — has no bearing on the actual screening data.

const namesByState = {
  Assam: {
    male: ['Bhaskar', 'Deepak', 'Hemanta', 'Jintu', 'Pranab', 'Rituraj', 'Anup'],
    female: ['Anjali', 'Bornali', 'Deepika', 'Junu', 'Mridula', 'Rupali', 'Sangeeta'],
    surnames: ['Baruah', 'Bora', 'Das', 'Gogoi', 'Hazarika', 'Kalita', 'Saikia'],
  },
  Meghalaya: {
    male: ['Banteilang', 'Kitboklang', 'Larsing', 'Pynshai', 'Wanshan', 'Ibansara'],
    female: ['Bandashisha', 'Iaibiangki', 'Kmenlang', 'Pynshngainlin', 'Wanhunlang'],
    surnames: ['Marak', 'Momin', 'Sangma', 'Lyngdoh', 'Kharshiing', 'Nongrum', 'Syiem'],
  },
  Mizoram: {
    male: ['Lalrinliana', 'Vanlalruata', 'Zoramthanga', 'Lalhruaitluanga', 'Rothanga'],
    female: ['Lalrinpuii', 'Zonunsangi', 'Lalthanpuii', 'Ramdinthari', 'Vanlalhriati'],
    surnames: ['Sailo', 'Ralte', 'Colney', 'Chhangte', 'Hnamte', 'Zote'],
  },
  Nagaland: {
    male: ['Akum', 'Imnala', 'Kevi', 'Nzan', 'Toli', 'Chubatemjen'],
    female: ['Amenla', 'Bendangla', 'Chubalemla', 'Imlisenla', 'Kekhriengunuo'],
    surnames: ['Ao', 'Angami', 'Chishi', 'Kikon', 'Lotha', 'Zhimomi', 'Sema'],
  },
  Manipur: {
    male: ['Angom', 'Ibomcha', 'Naoba', 'Rajkumar', 'Sanajaoba', 'Yumnam'],
    female: ['Anita', 'Ibemhal', 'Nganbi', 'Rebika', 'Sanatombi', 'Momon'],
    surnames: ['Singh', 'Meitei', 'Sharma', 'Devi', 'Khuman', 'Thokchom'],
  },
  Tripura: {
    male: ['Bikash', 'Debashish', 'Joydeep', 'Manik', 'Subrata', 'Tapan'],
    female: ['Anamika', 'Bandana', 'Chandana', 'Mousumi', 'Rina', 'Suchitra'],
    surnames: ['Debbarma', 'Tripura', 'Reang', 'Jamatia', 'Chakma', 'Roy'],
  },
  'Arunachal Pradesh': {
    male: ['Bomdila', 'Kipa', 'Nabam', 'Tage', 'Taba', 'Yeshi'],
    female: ['Yashi', 'Karso', 'Nima', 'Tania', 'Yashe', 'Doli'],
    surnames: ['Tayeng', 'Riba', 'Perme', 'Yein', 'Nyodu', 'Kri'],
  },
  Sikkim: {
    male: ['Dawa', 'Pemba', 'Sonam', 'Tenzin', 'Karma', 'Namgyal'],
    female: ['Pema', 'Doma', 'Yangchen', 'Choden', 'Dolma', 'Tshering'],
    surnames: ['Bhutia', 'Lepcha', 'Chettri', 'Rai', 'Gurung', 'Subba'],
  },
};

const fallback = {
  male: ['Amit', 'Rahul', 'Suresh'],
  female: ['Priya', 'Neha', 'Sunita'],
  surnames: ['Kumar', 'Sharma', 'Das'],
};

function pick(arr) {
  return arr[Math.floor(Math.random() * arr.length)];
}

// sex: 1 = male, 0 = female (matches the dataset's own encoding)
function generateName(state, sex) {
  const pool = namesByState[state] || fallback;
  const first = pick(sex === 1 ? pool.male : pool.female);
  const last = pick(pool.surnames);
  return `${first} ${last}`;
}

module.exports = { generateName };
