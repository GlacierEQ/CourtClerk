// Short codes used in dataset.json -> docs/manifest.json document ids.
const CODES = {
  coi: 'constitution-of-india',
  bns: 'bharatiya-nyaya-sanhita-2023',
  ipc: 'indian-penal-code-1860',
  bnss: 'bharatiya-nagarik-suraksha-sanhita-2023',
  crpc: 'code-of-criminal-procedure-1973',
  bsa: 'bharatiya-sakshya-adhiniyam-2023',
  iea: 'indian-evidence-act-1872',
  pocso: 'pocso-act-2012',
  scst: 'sc-st-atrocities-act-1989',
  dowry: 'dowry-prohibition-act-1961',
  cpc: 'code-of-civil-procedure-1908',
  contract: 'indian-contract-act-1872',
  sra: 'specific-relief-act-1963',
  limitation: 'limitation-act-1963',
  tpa: 'transfer-of-property-act-1882',
  arbitration: 'arbitration-and-conciliation-act-1996',
  ni: 'negotiable-instruments-act-1881',
  rti: 'right-to-information-act-2005',
  lsa: 'legal-services-authorities-act-1987',
  mva: 'motor-vehicles-act-1988',
  cpa: 'consumer-protection-act-2019',
  rera: 'rera-2016',
  it: 'information-technology-act-2000',
  dpdp: 'digital-personal-data-protection-act-2023',
  hma: 'hindu-marriage-act-1955',
  sma: 'special-marriage-act-1954',
  hsa: 'hindu-succession-act-1956',
  hama: 'hindu-adoptions-and-maintenance-act-1956',
  dv: 'domestic-violence-act-2005',
  mwa: 'muslim-women-protection-of-rights-on-marriage-act-2019',
  dmma: 'dissolution-of-muslim-marriages-act-1939',
  gwa: 'guardians-and-wards-act-1890',
  pcma: 'prohibition-of-child-marriage-act-2006',
  scit: 'senior-citizens-act-2007',
  isa: 'indian-succession-act-1925',
  wages: 'code-on-wages-2019',
  irc: 'industrial-relations-code-2020',
  ssc: 'code-on-social-security-2020',
  osh: 'osh-code-2020',
  posh: 'posh-act-2013'
};

const toProvision = code => {
  const [short, num] = code.split(':');
  if (!CODES[short]) throw new Error(`unknown act code "${short}"`);
  return `${CODES[short]}:${num}`;
};

module.exports = { CODES, toProvision };
