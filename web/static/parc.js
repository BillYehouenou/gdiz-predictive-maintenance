import { CAUSES, LIBELLES_STATUT, dateLongue, erreur, esc, heure, jourCourt, lire, millions, montant, nombre, pourcent, squelette } from "./commun.js";

const $ = (id) => document.getElementById(id);
let ordres = []; // ordres de travail : semaine et pannes évitées

// Indicateurs : valeur, écart à la période précédente et explication du calcul (ouverte par le « + »)
const KPIS = [
  {
    cle: "disponibilite", libelle: "Disponibilité", unite: "%", dec: 1, plusEstMieux: true,
    valeur: (a) => (a.disponibilite == null ? null : a.disponibilite * 100), ecart: (e) => `${nombre(e, 1)} pt`,
    explication: (a) => {
      const panne = a.disponibilite ? (a.heures_marche * (1 - a.disponibilite)) / a.disponibilite : 0;
      return { titre: "Part du temps de marche sans panne", formule: ["Heures de marche", "Marche + panne"],
        lignes: [["Heures de marche du parc", `${nombre(a.heures_marche)} h`], ["Heures en panne", `${nombre(panne)} h`]],
        total: ["Disponibilité", pourcent(a.disponibilite, 2)],
        note: "Hors week-ends, délestages SBEE et entretiens planifiés : ils ne disent rien de l'état des machines." };
    },
  },
  {
    cle: "mtbf", libelle: "MTBF", unite: "h", dec: 0, plusEstMieux: true, valeur: (a) => a.mtbf_h, ecart: (e) => `${nombre(e)} h`,
    explication: (a) => ({ titre: "Temps moyen entre deux pannes", formule: ["Heures de marche", "Nombre de pannes"],
      lignes: [["Heures de marche du parc", `${nombre(a.heures_marche)} h`], ["Pannes subies", nombre(a.pannes)]],
      total: ["MTBF", `${nombre(a.mtbf_h)} h`],
      note: "Hors week-ends, délestages SBEE et arrêts d'entretien. Plus il est haut, mieux c'est." }),
  },
  {
    cle: "mttr", libelle: "MTTR", unite: "h", dec: 1, plusEstMieux: false,
    valeur: (a) => (a.pannes ? a.heures_arret / a.pannes : null), ecart: (e) => `${nombre(e, 1)} h`,
    explication: (a) => ({ titre: "Durée moyenne d'une réparation", formule: ["Heures de réparation", "Nombre de pannes"],
      lignes: [["Heures de réparation", `${nombre(a.heures_arret)} h`], ["Pannes subies", nombre(a.pannes)]],
      total: ["MTTR", `${nombre(a.pannes ? a.heures_arret / a.pannes : null, 1)} h`],
      note: "Chaque heure de réparation est de la production perdue et un technicien mobilisé. Plus il est bas, mieux c'est." }),
  },
  {
    cle: "planifiee", libelle: "Maintenance planifiée", unite: "% des heures", dec: 0, plusEstMieux: true,
    valeur: (a) => (a.heures_entretien + a.heures_arret ? (100 * a.heures_entretien) / (a.heures_entretien + a.heures_arret) : null),
    ecart: (e) => `${nombre(e)} pt`,
    explication: (a) => ({ titre: "Part des arrêts machine qui étaient prévus", formule: ["Heures d'entretien", "Entretien + réparation"],
      lignes: [["Heures d'entretien préventif", `${nombre(a.heures_entretien)} h`], ["Heures de réparation", `${nombre(a.heures_arret)} h`]],
      total: ["Maintenance planifiée", `${nombre(a.heures_entretien + a.heures_arret ? (100 * a.heures_entretien) / (a.heures_entretien + a.heures_arret) : null)} %`],
      note: "Un arrêt planifié coûte moins qu'une panne : c'est ce que le modèle cherche à faire monter." }),
  },
];

const delta = (k, a, p, libellePrec) => {
  const v = k.valeur(a), w = p && k.valeur(p);
  if (v == null || w == null) return "";
  const e = v - w, nul = Number(Math.abs(e).toFixed(k.dec)) === 0; // « = » si l'écart arrondi est nul
  const sens = nul ? "" : (e > 0) === k.plusEstMieux ? "bon" : "mauvais";
  return `<p class="delta ${sens}">${nul ? "=" : e > 0 ? "▲ +" : "▼ −"}${esc(k.ecart(Math.abs(e)))} vs ${esc(libellePrec.replace("jours précédents", "j préc."))}</p>`;
};

const explication = ({ titre, formule, lignes, total, note }) => `<div class="explication" role="dialog" aria-label="${esc(titre)}">
  <b>${esc(titre)}</b>
  <div class="formule"><b>${esc(formule[0])}</b><span>÷</span><b>${esc(formule[1])}</b></div>
  <dl>${lignes.map(([l, v]) => `<div><dt>${esc(l)}</dt><dd>${esc(v)}</dd></div>`).join("")}
    <div class="total"><dt>${esc(total[0])}</dt><dd>${esc(total[1])}</dd></div></dl>
  <p>${esc(note)}</p>
</div>`;

const carteKpi = (cle, libelle, valeur, unite, pied, detail) => `<article class="kpi" data-kpi="${cle}">
  <h3>${esc(libelle)}</h3>
  <p class="kpi-valeur">${valeur}<small>${esc(unite)}</small></p>
  ${pied}
  <button type="button" class="plus" aria-expanded="false" aria-label="Explication : ${esc(libelle)}">
    <svg aria-hidden="true" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
  </button>
  ${detail}
</article>`;

function afficherIndicateurs(t) {
  const a = t.indicateurs, p = t.indicateurs_precedents;
  const cartes = KPIS.map((k) =>
    carteKpi(k.cle, k.libelle, nombre(k.valeur(a), k.dec), k.unite, delta(k, a, p, t.periode.libelle_precedente), explication(k.explication(a))),
  );
  // Pannes évitées : ordres clôturés « défaut confirmé », valorisés comme une panne de durée typique remplacée par l'intervention
  const evitees = ordres.filter((o) => o.resultat === "defaut_confirme");
  const gain = evitees.reduce((s, o) => s + o.production_preservee, 0);
  cartes.push(carteKpi("evitees", "Pannes évitées", nombre(evitees.length), `≈ ${montant(gain)} FCFA`,
    '<p class="delta">à la clôture des ordres de travail</p>',
    explication({ titre: "Pannes évitées grâce aux alertes", formule: ["Ordres clôturés", "« Défaut confirmé »"],
      lignes: [["Ordres de travail clôturés", nombre(ordres.filter((o) => o.statut === "cloture").length)], ["Défaut confirmé par le technicien", nombre(evitees.length)]],
      total: ["Production préservée", `${montant(gain)} FCFA`],
      note: "Chaque panne évitée vaut la production de la machine pendant l'arrêt moyen d'une panne de ce type (gamme L, M ou H) : capacité × marge × durée moyenne de réparation. Le compte rendu sert d'étiquette au modèle." })));
  $("kpis").innerHTML = cartes.join("");
}

// Une seule explication ouverte à la fois ; fermée par la croix, Échap ou un clic ailleurs
function fermerExplications(sauf) {
  document.querySelectorAll(".kpi.ouvert").forEach((k) => {
    if (k === sauf) return;
    k.classList.remove("ouvert");
    k.querySelector(".plus").setAttribute("aria-expanded", "false");
  });
}
$("kpis").addEventListener("click", (e) => {
  const bouton = e.target.closest(".plus");
  if (!bouton) return;
  const kpi = bouton.closest(".kpi"), ouvert = !kpi.classList.contains("ouvert");
  fermerExplications(kpi);
  kpi.classList.toggle("ouvert", ouvert);
  bouton.setAttribute("aria-expanded", String(ouvert));
});
document.addEventListener("click", (e) => { if (!e.target.closest(".kpi")) fermerExplications(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") fermerExplications(); });

// Barres par gamme : seulement les causes présentes, légende commune en dessous
function afficherCauses(t) {
  const parGamme = { L: {}, M: {}, H: {} };
  t.pannes_par_gamme.forEach((p) => { parGamme[p.gamme][p.cause] = p.pannes; });
  const max = Math.max(1, ...t.pannes_par_gamme.map((p) => p.pannes));
  $("causes-sous-titre").textContent = `${t.periode.libelle} · ${nombre(t.indicateurs.pannes)} pannes`;
  if (!t.indicateurs.pannes) { $("causes").innerHTML = '<p class="vide">Aucune panne sur la période.</p>'; return; }
  const groupes = ["L", "M", "H"].map((g) => {
    const causes = Object.keys(CAUSES).filter((c) => parGamme[g][c]);
    const total = causes.reduce((s, c) => s + parGamme[g][c], 0);
    const barres = causes.map((c) => `<div class="barre" title="${esc(CAUSES[c].libelle)} · ${parGamme[g][c]}">
      <span>${parGamme[g][c]}</span><div style="height: ${Math.round((parGamme[g][c] / max) * 120)}px; background: ${CAUSES[c].couleur}"></div></div>`);
    return `<div class="groupe"><div class="barres">${barres.join("")}</div>
      <div class="groupe-pied"><b>Gamme ${g}</b><span class="discret">${total} panne${total > 1 ? "s" : ""}</span></div></div>`;
  });
  $("causes").innerHTML = `<div class="groupes" role="img" aria-label="Pannes par gamme et par cause">${groupes.join("")}</div>
    <ul class="legende">${Object.values(CAUSES).map((c) => `<li><span class="point" style="background: ${c.couleur}"></span>${esc(c.libelle)}</li>`).join("")}</ul>`;
}

// Coût par semaine (3 mois ou moins) ou par mois : période en noir, précédente en gris juste à côté
function afficherCout(t) {
  const serie = t.cout_serie, prec = t.cout_serie_precedente.slice(0, serie.length);
  const total = t.indicateurs.cout, totalPrec = t.indicateurs_precedents?.cout;
  let variation = "";
  if (totalPrec) {
    const e = (total - totalPrec) / totalPrec;
    variation = `<p class="delta ${e <= 0 ? "bon" : "mauvais"}">${e <= 0 ? "▼ −" : "▲ +"}${nombre(Math.abs(e) * 100)} % vs ${esc(t.periode.libelle_precedente)} (≈ ${millions(totalPrec)})</p>`;
  }
  $("cout-total").innerHTML = `<p class="cout-total"><b>${millions(total)}</b> FCFA · ${esc(t.periode.libelle)}</p>${variation}`;
  $("cout-legende").innerHTML = `<li><span class="temoin" style="background: var(--texte)"></span>${esc(t.periode.libelle)}</li>` +
    (prec.length ? `<li><span class="temoin" style="background: var(--gris-clair)"></span>${esc(t.periode.libelle_precedente)}</li>` : "");
  if (!serie.length) { $("cout").innerHTML = '<p class="vide">Aucune panne sur la période.</p>'; return; }
  const max = Math.max(1, ...serie.map((p) => p.cout), ...prec.map((p) => p.cout));
  const mensuel = serie.length > 1 && serie.every((p) => p.debut.endsWith("-01"));
  const etiquette = (iso) => new Date(iso).toLocaleDateString("fr-FR", mensuel ? { month: "short" } : { day: "2-digit", month: "2-digit" });
  const h = (v) => Math.round((v / max) * 150);
  const valeurs = serie.length <= 13;
  $("cout").innerHTML = `<div class="cout" style="--n: ${serie.length}" role="img" aria-label="Coût des pannes par ${mensuel ? "mois" : "semaine"}">${serie
    .map((p, i) => `<div class="colonne" title="${esc(etiquette(p.debut))} · ${millions(p.cout)}${prec[i] ? ` (${millions(prec[i].cout)} avant)` : ""}">
      <div class="paire">${prec[i] ? `<div class="prec" style="height: ${h(prec[i].cout)}px"></div>` : ""}
        <div class="actuelle" style="height: ${h(p.cout)}px">${valeurs && p.cout ? `<span>${nombre(p.cout / 1e6, 1)}</span>` : ""}</div></div>
      <span class="axe">${valeurs || i % Math.ceil(serie.length / 12) === 0 ? esc(etiquette(p.debut)) : ""}</span>
    </div>`)
    .join("")}</div>`;
}

// Plan de l'atelier : une case par machine, couleur et symbole du statut ; légende avec les effectifs
function afficherPlan(etat) {
  $("plan").innerHTML = `<div class="plan">${etat.machines
    .map((m) => `<a href="/machines/${esc(m.id_machine)}" class="case statut-${esc(m.statut)}" title="M${esc(m.numero)} · ${esc(m.nom)} · ${esc(LIBELLES_STATUT[m.statut])}">${esc(m.numero)}</a>`)
    .join("")}</div>
    <ul class="etats" aria-label="Légende des états">${Object.entries(LIBELLES_STATUT)
      .map(([s, l]) => `<li class="statut-${s}">${l} <b>${etat.comptes[s] ?? 0}</b></li>`)
      .join("")}</ul>`;
}

// Semaine des données : jours (aujourd'hui en bleu, week-end en gris, un point par intervention) et ordres de la semaine
function afficherSemaine(fin, machines) {
  const aujourdhui = new Date(fin.slice(0, 10) + "T00:00");
  const lundi = new Date(aujourdhui);
  lundi.setDate(lundi.getDate() - ((lundi.getDay() + 6) % 7));
  const jours = [...Array(7).keys()].map((k) => new Date(lundi.getFullYear(), lundi.getMonth(), lundi.getDate() + k));
  const memeJour = (iso, j) => new Date(iso).toDateString() === j.toDateString();
  const semaine = ordres.filter((o) => jours.some((j) => memeJour(o.creneau, j)));
  const statutMachine = Object.fromEntries(machines.map((m) => [m.id_machine, m.statut]));
  $("semaine-dates").textContent = `${jours[0].toLocaleDateString("fr-FR", { day: "numeric", month: "short" })} – ${jours[6].toLocaleDateString("fr-FR", { day: "numeric", month: "short" })}`;
  const bandeau = jours.map((j, k) => {
    const o = semaine.find((x) => memeJour(x.creneau, j));
    const classes = [j.getTime() === aujourdhui.getTime() ? "aujourdhui" : "", k >= 5 ? "week-end" : ""].join(" ");
    return `<div class="jour ${classes}"><span>${"LMMJVSD"[k]}</span><b>${j.getDate()}</b><i class="${o ? `point-${o.statut}` : ""}"></i></div>`;
  });
  const lignes = semaine.map((o) => `<li class="${o.statut === "cloture" ? "faite" : ""}">
    <div class="quand"><b>${esc(jourCourt(o.creneau))}</b><span>${esc(heure(o.creneau))}</span></div>
    <a class="tuile statut-${esc(statutMachine[o.id_machine] ?? "normal")}" href="/machines/${esc(o.id_machine)}">M${esc(o.numero)}</a>
    <span class="quoi">${esc(o.cause_predite ?? "Contrôle")}</span>
    <span class="pastille ${o.statut === "cloture" ? "verte" : "bleue"}">${o.statut === "cloture" ? "Fait" : "Planifié"}</span>
  </li>`);
  $("semaine").innerHTML = `<div class="bandeau">${bandeau.join("")}</div>${lignes.length
    ? `<ul class="agenda">${lignes.join("")}</ul>`
    : `<p class="vide">Aucune intervention cette semaine. <a href="/machines">Planifier depuis la machine la plus à risque</a>.</p>`}`;
}

let enAlerte = null, dateDonnees = "";
const majSousTitre = () => {
  const attention = enAlerte == null ? "" : enAlerte ? `${enAlerte} machine${enAlerte > 1 ? "s demandent" : " demande"} votre attention` : "Aucune machine en alerte";
  $("sous-titre").textContent = [attention, dateDonnees && `données au ${dateDonnees}`].filter(Boolean).join(" · ");
};

async function chargerPeriode(code) {
  document.querySelectorAll("#periodes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.periode === code)));
  ["kpis", "causes", "cout"].forEach((id) => { $(id).innerHTML = squelette(id === "kpis" ? 110 : 200); });
  try {
    const t = await lire(`/parc?periode=${code}`);
    afficherIndicateurs(t);
    afficherCauses(t);
    afficherCout(t);
  } catch (e) {
    erreur($("kpis"), e, () => chargerPeriode(code));
    $("causes").innerHTML = $("cout").innerHTML = "";
  }
}

async function chargerEtat() {
  $("plan").innerHTML = squelette(300);
  $("semaine").innerHTML = squelette(300);
  try {
    const etat = await lire("/etat");
    enAlerte = etat.machines.filter((m) => m.statut !== "normal").length;
    dateDonnees = `${dateLongue(etat.fin_donnees)} · ${heure(etat.fin_donnees)}`;
    majSousTitre();
    afficherPlan(etat);
    afficherSemaine(etat.fin_donnees, etat.machines);
  } catch (e) {
    erreur($("plan"), e, chargerEtat);
    $("semaine").innerHTML = "";
  }
}

let periode = new URLSearchParams(window.location.search).get("periode") ?? "30j";
document.querySelectorAll("#periodes button").forEach((b) =>
  b.addEventListener("click", () => {
    periode = b.dataset.periode;
    history.replaceState(null, "", `?periode=${periode}`);
    chargerPeriode(periode);
  }),
);
ordres = await lire("/interventions").catch(() => []);
chargerPeriode(periode);
chargerEtat();
