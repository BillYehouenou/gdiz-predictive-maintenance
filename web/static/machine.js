import { CAUSES, LIBELLES_STATUT, dateLongue, envoyer, erreur, esc, heure, lire, nombre, pourcent, squelette } from "./commun.js";

const conteneur = document.getElementById("fiche");
const idMachine = conteneur.dataset.machine;
const choix = document.getElementById("choix-machine");

// Ce que la cause veut dire pour l'atelier, en une action
const ACTIONS = {
  "Usure et entretien": "Prévoir le changement d'outil avant la rupture",
  Surchauffe: "Nettoyer la machine et vérifier le refroidissement",
  "Surcharge mécanique": "Contrôler roulements, alignement et graissage",
  "Environnement / réseau": "Protéger la machine de la poussière et des variations de tension",
};
// Photos d'illustration (Unsplash, web/static/machines/CREDITS.md) : une par type de machine de la chaîne
const PHOTOS = { Cardeuse: "cardeuse.jpg", "Continu à filer": "continu-a-filer.jpg", "Métier à tisser": "metier-a-tisser.jpg", Rameuse: "rameuse.jpg" };
const ZONES_ISO = { A: "machine comme neuve", B: "fonctionnement normal", C: "à corriger à la prochaine occasion", D: "dommages possibles" };
const icone = (chemin, taille = 14) => `<svg aria-hidden="true" width="${taille}" height="${taille}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${chemin}</svg>`;
const CLE = '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>';
const CALENDRIER = '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>';

// Libellé de santé aligné sur le statut affiché partout ailleurs (plan, badge) : une seule lecture de l'état
const SANTES = {
  en_panne: { libelle: "En panne", couleur: "var(--rouge)", fond: "var(--rouge-pale)", encre: "var(--rouge-encre)" },
  panne_predite: { libelle: "Critique", couleur: "var(--orange)", fond: "var(--orange-pale)", encre: "var(--orange-encre)" },
  surveillance: { libelle: "À surveiller", couleur: "var(--jaune)", fond: "var(--jaune-pale)", encre: "var(--jaune-encre)" },
  normal: { libelle: "Bonne", couleur: "var(--vert)", fond: "var(--vert-pale)", encre: "var(--vert-encre)" },
};

function anneau(sante, couleur, fond) {
  const tour = 2 * Math.PI * 50;
  return `<svg class="anneau" width="112" height="112" viewBox="0 0 120 120" role="img" aria-label="Santé ${sante} sur 100">
    <circle cx="60" cy="60" r="50" fill="none" stroke="${fond}" stroke-width="12"></circle>
    <circle cx="60" cy="60" r="50" fill="none" stroke="${couleur}" stroke-width="12" stroke-linecap="round" stroke-dasharray="${((Math.max(sante, 1) / 100) * tour).toFixed(1)} ${tour.toFixed(1)}" transform="rotate(-90 60 60)"></circle>
    <text x="60" y="64" font-size="30" font-weight="700" fill="var(--texte)" text-anchor="middle">${sante}</text>
    <text x="60" y="84" font-size="12" fill="var(--texte-3)" text-anchor="middle">/ 100</text>
  </svg>`;
}

function carteSante(f) {
  const s = SANTES[f.statut];
  return `<section class="carte sante">${anneau(f.sante, s.couleur, s.fond)}
    <div>
      <h2 class="discret">Santé</h2>
      <p class="grand" style="color: ${s.encre}">${s.libelle}</p>
      <hr>
      <p class="discret">Risque de panne à 5 jours</p>
      <p class="moyen">${pourcent(f.risque)}</p>
      <p class="discret">Seuil d'alerte ${pourcent(f.seuil)}</p>
    </div>
  </section>`;
}

// Cause probable : la règle ISO 20816-3 sur la vibration et le modèle (familles des valeurs SHAP), comparés
function carteCause(f) {
  const regle = f.zone_iso === "C" || f.zone_iso === "D" ? "Surcharge mécanique" : null;
  const ml = f.cause && f.cause !== "Aucun signal dominant" ? f.cause : null;
  const cause = ml ?? regle;
  if (!cause) {
    return `<section class="carte cause neutre"><h2 class="discret">Cause probable</h2><p class="moyen">Aucune cause dominante</p>
      <p class="discret">Machine sous le seuil d'alerte${f.vibration != null ? `, vibration ${nombre(f.vibration, 2)} mm/s en zone ${f.zone_iso} (${ZONES_ISO[f.zone_iso]})` : ""}.</p></section>`;
  }
  const accord = regle && ml ? (regle === ml ? "Règle et ML d'accord" : "Règle et ML divergent") : regle ? "Règle seule" : "ML seul";
  const signaux = f.contributions.filter((c) => c.famille === ml).map((c) => c.libelle.toLowerCase());
  return `<section class="carte cause">
    <div class="carte-tete"><div><h2>Cause probable</h2><p class="moyen">${esc(cause)}</p></div><span class="pastille noire">${accord}</span></div>
    <div class="avis">
      <div><span class="etiquette">Règle</span><div><b>Vibration ${nombre(f.vibration, 2)} mm/s : zone ${esc(f.zone_iso ?? "—")}</b>
        <p>ISO 20816-3, seuil C à 2,8 mm/s · ${esc(ZONES_ISO[f.zone_iso] ?? "")}</p></div></div>
      <div><span class="etiquette">ML</span><div><b>${esc(ml ?? "Sous le seuil d'alerte")}</b>
        <p>${signaux.length ? esc(signaux.join(", ")) : `risque ${pourcent(f.risque)} pour un seuil de ${pourcent(f.seuil)}`}</p></div></div>
    </div>
    <p class="action">${icone(CLE)}<b>${esc(ACTIONS[cause] ?? "Inspecter la machine")}</b></p>
  </section>`;
}

// Planifier : créneaux sur les arrêts du week-end ; un seul ordre ouvert par machine
// Équipe en poste sur le créneau choisi : le conseillé d'abord, les techniciens déjà pris grisés
function optionsTechniciens(creneau) {
  const ordre = [...creneau.techniciens].sort((a, b) => b.conseille - a.conseille || b.disponible - a.disponible);
  return ordre.map((t) => `<option value="${esc(t.id_technicien)}" ${t.disponible ? "" : "disabled"} ${t.conseille ? "selected" : ""}>
    ${esc(t.nom)} · ${esc(t.specialite)} · ${t.disponible ? (t.conseille ? "conseillé" : "disponible") : "occupé"}</option>`).join("")
    || '<option value="" disabled selected>Aucun technicien en poste</option>';
}

function cartePlanifier(creneaux, ouvert) {
  const tete = `<div class="carte-tete"><div class="tete-icone"><span class="icone-carre">${icone(CALENDRIER, 16)}</span><div>
    <h2>Planifier une intervention</h2><span class="discret">${ouvert ? "Un ordre de travail est déjà ouvert pour cette machine" : `${creneaux.length} créneaux sur les arrêts du week-end · atelier à l'arrêt, aucune production perdue`}</span></div></div></div>`;
  if (ouvert) {
    return `<section class="carte planifier" id="planifier">${tete}
      <p class="planifie">${icone(CALENDRIER)}OT-${ouvert.id} planifié le <b>${esc(dateLongue(ouvert.creneau))} · ${esc(heure(ouvert.creneau))}</b>
        avec <b>${esc(ouvert.technicien_nom)}</b> <a href="/interventions?ot=${ouvert.id}">Voir l'ordre de travail</a></p></section>`;
  }
  return `<section class="carte planifier" id="planifier">${tete}
    <form id="form-ot">
      <div class="creneaux" role="radiogroup" aria-label="Créneau">${creneaux.map((c, i) => `<label class="option">
        <input type="radio" name="creneau" value="${esc(c.debut)}" ${i === 0 ? "checked" : ""}>
        <span><b>${esc(dateLongue(c.debut))} · ${esc(heure(c.debut))} – ${esc(heure(c.fin))}${c.conseille ? '<span class="pastille bleue">Conseillé</span>' : ""}</b>
          <small>Arrêt du week-end : aucune production perdue</small></span>
      </label>`).join("")}</div>
      <div class="form-pied">
        <label class="champ-technicien">Technicien<select name="technicien" class="champ" id="technicien" required></select></label>
        <span class="discret" id="ot-message"></span>
        <button type="submit" class="btn bleu">${icone(CALENDRIER)}Créer l'ordre de travail</button>
      </div>
    </form>
  </section>`;
}

// Plage d'un capteur : vert jusqu'à la limite, rouge au-delà (l'inverse pour un minimum) ; le point est la pire valeur
function capteur(c) {
  const minimum = c.sens === "min";
  const bas = c.limite * (minimum ? 0.9 : 0.5), haut = c.limite * (minimum ? 1.15 : 1.25);
  const pos = (v) => Math.min(98, Math.max(2, ((v - bas) / (haut - bas)) * 100)).toFixed(1);
  const l = pos(c.limite), dec = c.unite === "mm/s" ? 2 : c.valeur > 100 ? 0 : 1;
  const piste = minimum ? `var(--rouge-pale) ${l}%, var(--vert-pale) ${l}%` : `var(--vert-pale) ${l}%, var(--rouge-pale) ${l}%`;
  return `<div class="capteur">
    <div><b>${esc(c.libelle)}</b><span class="discret">${minimum ? "minimum" : "limite"} ${nombre(c.limite, 1)} ${esc(c.unite)}</span></div>
    <div class="plage" style="background: linear-gradient(90deg, ${piste})" role="img" aria-label="${esc(c.libelle)} ${c.hors_limite ? "hors limite" : "dans la limite"}">
      <span class="limite" style="left: ${l}%"></span>
      ${c.valeur == null ? "" : `<span class="valeur" style="left: ${pos(c.valeur)}%; background: ${c.hors_limite ? "var(--rouge)" : "var(--vert)"}"></span>`}
    </div>
    <span class="capteur-valeur${c.hors_limite ? " hors" : ""}">${c.valeur == null ? "—" : nombre(c.valeur, dec)}<small>${esc(c.unite)}</small></span>
  </div>`;
}

// Historique sur 12 mois : une ligne par cause, un point par panne subie, un anneau vert par panne évitée (ordre clôturé)
function historique(f, evitees) {
  const fin = Math.max(new Date(f.fin_donnees).getTime(), ...evitees.map((o) => new Date(o.creneau).getTime()));
  const debut = fin - 365 * 864e5;
  const x = (iso) => (Math.min(1, Math.max(0, (new Date(iso).getTime() - debut) / (fin - debut))) * 100).toFixed(2);
  const date = (iso) => new Date(iso).toLocaleDateString("fr-FR", { day: "2-digit", month: "2-digit" });
  const lignes = Object.entries(CAUSES).map(([code, c]) => {
    const subies = f.historique.filter((e) => e.cause === code), sauvees = evitees.filter((o) => (o.cause_reelle ?? "RNF") === code);
    const points = [...subies.map((e) => `<i class="evt" style="left: ${x(e.date)}%; background: ${c.couleur}" title="${esc(date(e.date))}"><span>${esc(date(e.date))}</span></i>`),
      ...sauvees.map((o) => `<i class="evt evitee" style="left: ${x(o.creneau)}%" title="Évitée ${esc(date(o.creneau))}"><span>${esc(date(o.creneau))}</span></i>`)];
    return `<div class="ligne-cause"><span><span class="point" style="background: ${c.couleur}"></span>${esc(c.libelle)} <b>${subies.length + sauvees.length}</b></span>
      <div class="piste">${points.join("")}</div></div>`;
  });
  const mois = [...Array(12).keys()].map((k) => new Date(debut + (k + 0.5) * (fin - debut) / 12).toLocaleDateString("fr-FR", { month: "short" }));
  return `<div class="historique" role="img" aria-label="${f.historique.length} pannes subies et ${evitees.length} évitées en 12 mois">${lignes.join("")}
    <div class="ligne-cause axe"><span></span><div class="mois">${mois.map((m) => `<span>${esc(m)}</span>`).join("")}</div></div></div>`;
}

function afficher(f, creneaux, ordres) {
  const ouvert = ordres.find((o) => o.statut === "planifie");
  const evitees = ordres.filter((o) => o.resultat === "defaut_confirme");
  const horsLimite = f.capteurs_30j.filter((c) => c.hors_limite).length;
  document.getElementById("nom-machine").textContent = `${f.nom} M${f.numero}`;
  const photo = document.getElementById("photo");
  photo.src = `/static/machines/${PHOTOS[f.nom]}`;
  photo.alt = `Photo d'illustration : ${f.nom.toLowerCase()}`;
  photo.hidden = false;
  document.getElementById("fil-etape").textContent = f.etape;
  document.getElementById("statut").innerHTML = `<span class="pastille statut-${esc(f.statut)}">${esc(LIBELLES_STATUT[f.statut])}</span>`;
  const article = f.nom.toLowerCase();
  document.getElementById("puces").innerHTML = [`${f.etape} · 1 ${article} sur ${f.machines_etape}`, `Gamme ${f.gamme}`, `Criticité ${nombre(f.criticite, f.criticite % 1 ? 1 : 0)}/10`]
    .map((p) => `<span class="puce">${esc(p)}</span>`).join("");
  conteneur.innerHTML = `
    <div class="rangee sante-cause">${carteSante(f)}${carteCause(f)}</div>
    ${cartePlanifier(creneaux, ouvert)}
    <section class="carte">
      <div class="carte-tete"><div><h2>Capteurs à surveiller</h2><span class="discret">Pire valeur des 30 derniers jours, face à la limite du parc</span></div>
        <span class="pastille ${horsLimite ? "rouge" : "verte"}">${horsLimite ? `${horsLimite} hors limite` : "Tout dans les limites"}</span></div>
      <div class="capteurs">${f.capteurs_30j.map(capteur).join("")}</div>
    </section>
    <section class="carte">
      <div class="carte-tete"><div><h2>Historique des pannes</h2><span class="discret">12 derniers mois · une ligne par cause</span></div>
        <ul class="legende"><li><span class="point" style="background: var(--texte-2)"></span>Panne subie</li><li><span class="point evitee"></span>Panne évitée</li></ul></div>
      ${historique(f, evitees)}
    </section>`;
  const form = document.getElementById("form-ot");
  const majTechniciens = () => {
    const choisi = form?.querySelector("input[name=creneau]:checked")?.value;
    const creneau = creneaux.find((c) => c.debut === choisi);
    if (creneau) document.getElementById("technicien").innerHTML = optionsTechniciens(creneau);
  };
  form?.addEventListener("change", (e) => { if (e.target.name === "creneau") majTechniciens(); });
  majTechniciens();
  form?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const bouton = form.querySelector("button");
    bouton.disabled = true;
    try {
      const d = new FormData(form);
      await envoyer("/interventions", { id_machine: idMachine, creneau: d.get("creneau"), technicien: d.get("technicien") });
      charger();
    } catch (err) {
      document.getElementById("ot-message").textContent = `Impossible de créer l'ordre : ${err.message}`;
      bouton.disabled = false;
    }
  });
}

async function charger() {
  conteneur.innerHTML = squelette(180) + squelette(160) + squelette(320);
  try {
    const [fiche, etat, creneaux, ordres] = await Promise.all([
      lire(`/machines/${idMachine}`), lire("/etat"), lire(`/machines/${idMachine}/creneaux`), lire(`/interventions?id_machine=${idMachine}`),
    ]);
    const ordre = { panne_predite: 0, en_panne: 1, surveillance: 2, normal: 3 };
    choix.innerHTML = [...etat.machines]
      .sort((a, b) => ordre[a.statut] - ordre[b.statut] || b.risque - a.risque || a.numero.localeCompare(b.numero))
      .map((m) => `<option value="${esc(m.id_machine)}" ${m.id_machine === idMachine ? "selected" : ""}>M${esc(m.numero)}</option>`)
      .join("");
    afficher({ ...fiche, fin_donnees: etat.fin_donnees }, creneaux, ordres);
  } catch (e) {
    erreur(conteneur, e, charger);
  }
}

choix.addEventListener("change", () => { window.location.href = `/machines/${choix.value}`; });
charger();
