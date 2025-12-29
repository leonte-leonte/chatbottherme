import fs from 'fs';
import puppeteer from 'puppeteer-extra';
import StealthPlugin from 'puppeteer-extra-plugin-stealth';
puppeteer.use(StealthPlugin());

// Punctul de plecare al crawler-ului.
const startingUrl = "https://therme.ro/";
// Fisiere output
const CHUNK_OUTPUT_FILE = "chunks_therme.jsonl"; // Numele fișierului de output pentru chunks

// -----------------------------------------------------------------------------
// SECȚIUNEA 1: FUNCȚII HELPER (Utilitare)
// -----------------------------------------------------------------------------

// v3.0: Funcție helper pentru pauză (înlocuiește page.waitForTimeout)
const wait = (ms) => new Promise(r => setTimeout(r, ms));

async function acceptCookies(page) {
    const selector = '#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll';
    try {
        await page.waitForSelector(selector, { visible: true, timeout: 7000 });
        await page.click(selector);
        console.log("🎉 Cookie-urile au fost acceptate.");
        await wait(1000); // Pauză mică după click
    } catch (error) {
        console.log("ℹ️ Banner-ul de cookie-uri nu a apărut sau a fost deja acceptat.");
    }
}

async function autoScroll(page) {
    console.log("📜 Realizăm scroll pentru a încărca tot conținutul...");
    await page.evaluate(async () => {
        await new Promise(resolve => {
            let totalHeight = 0;
            const distance = 800;
            const timer = setInterval(() => {
                const scrollHeight = document.body.scrollHeight;
                window.scrollBy(0, distance);
                totalHeight += distance;

                if (totalHeight >= scrollHeight - window.innerHeight) {
                    clearInterval(timer);
                    resolve();
                }
            }, 200);

             setTimeout(() => {
                clearInterval(timer);
                resolve();
                console.log("Scroll timeout de siguranță atins.");
            }, 15000); // 15 secunde max
        });
    });
     await wait(1000); // Pauză mai lungă după scroll pentru a lăsa AJAX-ul să termine
     console.log("✅ Scroll finalizat.");
}

// --- v2.9: Funcție helper pentru curățarea zgomotului, rulată înainte de extractoarele specifice ---
async function cleanPageNoise(page) {
     await page.evaluate(() => {
        const selectorsToRemove = [
             'nav', 'footer', '.footer', '.header', 'script', 'style', 'noscript', 'svg',
             '.social-links', '.back-to-top', '.sharer',
             '#CybotCookiebotDialog',
             '.zone-occupancies', '.zone-occupancies-mobile',
             '.th-loader', '.th-buffering',
             '.langswitch',
             '.search-container',
             '.breadcrumb' // Eliminăm și breadcrumbs
        ];
        document.querySelectorAll(selectorsToRemove.join(', ')).forEach(el => el.remove());
        // Eliminăm comentariile HTML
        document.querySelectorAll('body').forEach(el => {
             Array.from(el.childNodes).forEach(node => {
                 if (node.nodeType === Node.COMMENT_NODE) {
                       node.remove();
                 }
             });
        });
    });
}


// -----------------------------------------------------------------------------
// SECȚIUNEA 2: BIBLIOTECA DE FUNCȚII DE EXTRAGERE SPECIALIZATE
// -----------------------------------------------------------------------------

async function extractHomepageInfo(page) {
    return await page.evaluate(() => {
        const data = { pageType: 'Homepage', mainCarousel: [], contentBlocks: [] };
        const content = document.querySelector('#ajax-content') || document.body;

        content.querySelectorAll('.largecarousel .element-carousel-slide:not(.element-carousel-slide-duplicate)').forEach(slide => {
            const titleElement = slide.querySelector('h1, h2');
            if (titleElement) {
                data.mainCarousel.push({
                    title: titleElement.innerText.trim(),
                    description: slide.querySelector('p')?.innerText.trim() || '',
                    link: slide.querySelector('a.btn')?.href || null
                });
            }
        });
        content.querySelectorAll('.fullwidthlargemedia-latcontent, .media23-latcontent, .combo-largesmall-large, .combo-largesmall-small, section > .container > .row > div[class*="col-"]').forEach(block => {
            const titleElement = block.querySelector('h2, h3');
            const descriptionElement = block.querySelector('p');
            if (titleElement && (descriptionElement || block.querySelector('a.btn'))) {
                 if (!data.mainCarousel.some(item => item.title === titleElement.innerText.trim())) {
                    data.contentBlocks.push({
                        title: titleElement.innerText.trim(),
                        description: descriptionElement?.innerText.trim() || '',
                        link: block.querySelector('a.btn')?.href || null
                    });
                 }
            }
        });
        return data;
    });
}

// --- v3.4: FUNCȚIE CRITICĂ MODIFICATĂ ---
// Am modificat logica de extragere a "Prețuri Generale"
// pentru a diferenția prețurile simple (prosop) de cele duble (upgrade).
async function extractDetailedTarife(page) {
    const data = { pageType: 'Prices', zones: {} };

    // 1. Găsim toate link-urile către tab-uri
    const tabLinks = await page.$$('.page-tab-link');
    if (tabLinks.length === 0) {
         console.log("⚠️ Pagină de prețuri fără tab-uri detectată. Se extrage doar conținutul vizibil.");
         return null; 
    }

    // 2. Iterăm și facem click pe fiecare tab
    for (const link of tabLinks) {
        const tabName = await link.evaluate(el => el.innerText.trim());
        const tabId = await link.evaluate(el => el.dataset.tabId);
        if (!tabId) continue;

        console.log(`🌀 Procesăm tab-ul de prețuri: "${tabName}"`);
        try {
            await link.click();
            // Așteptăm ca tab-ul corespunzător să devină activ/vizibil
            await page.waitForSelector(`.page-tab[data-tab-id="${tabId}"].active`, { visible: true, timeout: 5000 });
            await wait(500); // Pauză scurtă pentru a se randa conținutul

            // 3. Extragem datele din tab-ul acum activ
            const tabContentData = await page.evaluate((currentTabName) => {
                const zonesData = {};
                const activeTabContent = document.querySelector('.page-tab.active');
                if (!activeTabContent) return null;

                // Extragem prețurile din zone (Galaxy, Palm, Elysium)
                activeTabContent.querySelectorAll('.pricelist-zone').forEach(zoneWrapper => {
                    const zoneNameElement = zoneWrapper.querySelector('h2');
                    const zoneName = zoneNameElement?.innerText.trim() || currentTabName; // Folosim numele tab-ului ca fallback
                    if (!zonesData[zoneName]) zonesData[zoneName] = [];

                    // Logica v3.2 (corectă) pentru prețuri de zonă
                    zoneWrapper.querySelectorAll('.pricelist-zone-duration-prices, .pricelist-additional-price-cat').forEach(section => {
                        const isRegularPrices = section.classList.contains('pricelist-zone-duration-prices');
                        const sectionName = section.querySelector('.prices-table-head .prices-table-showas, h3')?.innerText.trim() || 'Secțiune Necunoscută';

                        section.querySelectorAll('.prices-table-row').forEach(row => {
                            const rowName = row.querySelector('.prices-table-showas, strong')?.innerText.trim() || row.innerText.split('\n')[0]?.trim();
                            const prices = Array.from(row.querySelectorAll('.prices-table-pofweek, .prices-table-generic')).map(p => p.innerText.trim().replace('lei', '').replace('-', 'N/A').trim());
                            
                            let duration, type;
                            
                            if (isRegularPrices) {
                                duration = sectionName; // "3 hours"
                                type = rowName;         // "Adults"
                            } else {
                                duration = rowName;         // "3 hours"
                                type = sectionName;       // "Smart Pass 1+1"
                            }

                            if (type && duration && prices.length >= 2) {
                                zonesData[zoneName].push({ duration, type, monThuPrice: prices[0], friSunPrice: prices[1] });
                            } else if (type && duration && prices.length === 1) {
                                zonesData[zoneName].push({ duration, type, monThuPrice: prices[0], friSunPrice: prices[0] });
                            }
                        });
                    });
                     const notes = Array.from(zoneWrapper.querySelectorAll('.alert .alert-text, .note, .small-text, p:not(:has(strong))')).map(n => n.innerText.trim()).filter(t => t.length > 10).join(' ');
                     if(notes) zonesData[zoneName].push({ notes: notes });
                });
                
                // --- ÎNCEPUT BLOC MODIFICAT v3.4 ---
                // Extragem și prețurile globale (dacă există în acest tab)
                const globalPrices = activeTabContent.querySelector('.pricelist-global-container');
                if (globalPrices) {
                     const zoneName = `Prețuri Generale (${currentTabName})`;
                     if (!zonesData[zoneName]) zonesData[zoneName] = [];
                     
                     globalPrices.querySelectorAll('.prices-table-row').forEach(row => {
                         const type = row.querySelector('.prices-table-showas')?.innerText.trim();
                         if (!type) return;

                         const pofWeekPrices = Array.from(row.querySelectorAll('.prices-table-pofweek')).map(p => p.innerText.trim().replace('lei', '').replace('-', 'N/A').trim());
                         const genericPrice = row.querySelector('.prices-table-generic')?.innerText.trim().replace('lei', '').replace('-', 'N/A').trim();

                         if (pofWeekPrices.length === 2) {
                             // Este un preț de Upgrade (ex: Adults: 30.00 / 35.00)
                             zonesData[zoneName].push({ duration: 'N/A', type: type, monThuPrice: pofWeekPrices[0], friSunPrice: pofWeekPrices[1] });
                         } else if (genericPrice) {
                             // Este un preț simplu (ex: Renting a Towel: 29.00)
                             // Stocăm un flag special pentru a fi procesat corect de chunker
                             zonesData[zoneName].push({ duration: 'N/A', type: type, monThuPrice: genericPrice, friSunPrice: 'SINGLE_PRICE' });
                         }
                     });
                     // --- SFÂRȘIT BLOC MODIFICAT v3.4 ---

                     const globalNotes = Array.from(globalPrices.querySelectorAll('.alert .alert-text')).map(n => n.innerText.trim()).join(' ');
                     if(globalNotes) zonesData[zoneName].push({ notes: globalNotes });
                }

                // Extragem conținut text simplu (pentru tab-ul "Guests with special needs")
                if (Object.keys(zonesData).length === 0) {
                     const tabText = Array.from(activeTabContent.querySelectorAll('p, h2, h3, li')).map(el => el.innerText.trim()).join(' \n');
                     if (tabText) {
                           if (!zonesData[currentTabName]) zonesData[currentTabName] = [];
                           zonesData[currentTabName].push({ notes: tabText });
                     }
                }
                return zonesData;
            }, tabName); // Trimitem tabName în evaluate

            
            // --- Logica v3.3 (corectă) de concatenare ---
            if (tabContentData) {
                for (const [zoneName, pricesArray] of Object.entries(tabContentData)) {
                    if (!data.zones[zoneName]) {
                        data.zones[zoneName] = []; // Creăm array-ul dacă nu există
                    }
                    data.zones[zoneName].push(...pricesArray); // *Concatenăm* (adaugăm) prețurile, nu suprascriem
                }
            }
            // --- Sfârșit Logică v3.3 ---

        } catch (e) {
            console.error(`❌ Eroare la procesarea tab-ului de prețuri "${tabName}": ${e.message}`);
        }
    }
    return data;
}


async function extractOpeningHours(page) {
    console.log("🕰️ Aplicăm extractorul specific pentru Program...");
    return await page.evaluate(() => {
        const data = { pageType: 'OpeningHours', zones: [] };
        const container = document.querySelector('.whours-container');
        if (!container) return data;

        container.querySelectorAll('.whours-zone').forEach(zoneEl => {
            const zoneData = {
                name: zoneEl.querySelector('h2')?.innerText.trim() || 'Zonă Necunoscută',
                schedule: [],
                notes: ''
            };
            zoneEl.querySelectorAll('.whours-interval').forEach(intervalEl => {
                 const dayRange = intervalEl.querySelector('.whours-interval-showas')?.innerText.trim();
                 const hours = Array.from(intervalEl.querySelectorAll('.whours-interval-hour')).map(h => h.innerText.trim());
                 if (dayRange && hours.length === 2) {
                     zoneData.schedule.push({
                         days: dayRange,
                         open: hours[0],
                         close: hours[1]
                     });
                 }
            });
            const noteElement = zoneEl.querySelector('.alert .alert-text, .whours-zone-period > p');
            if (noteElement) {
                 zoneData.notes = noteElement.innerText.trim();
            }
            if(zoneData.schedule.length > 0) {
                 data.zones.push(zoneData);
            }
        });
        return data;
    });
}

// --- v2.9: Modificat pentru a gestiona tab-urile ---
async function extractActivitiesSchedule(page) {
     console.log("📅 Aplicăm extractorul specific pentru Orar Activități...");
     const data = { pageType: 'ActivitiesSchedule', days: [] };
     data.mainTitle = await page.evaluate(() => document.querySelector('h1')?.innerText.trim() || document.title);

     const tabLinks = await page.$$('.page-tab-link');
     if(tabLinks.length === 0) {
          console.log("⚠️ Pagina de orar activități nu are tab-uri. Extragem doar conținutul vizibil.");
          // Fallback: extragem doar conținutul vizibil (dacă există)
          const daySchedule = await page.evaluate((currentDayName) => {
               const activeTabContent = document.querySelector('.page-tab.active, .page-tabs-container'); // Fallback la container
               if (!activeTabContent) return null;
               const scheduleData = {
                   day: currentDayName,
                   title: activeTabContent.querySelector('h4')?.innerText.trim() || '',
                   activities: []
               };
               activeTabContent.querySelectorAll('div[style*="border-left"]').forEach(activityEl => {
                   // ... (logica de extragere a activităților) ...
                    const textContent = activityEl.innerText.trim();
                    if (textContent) {
                         const parts = textContent.split('\n');
                         if (parts.length >= 2) {
                             scheduleData.activities.push({
                                  name: parts.slice(0, -1).join(' '),
                                  time: parts[parts.length - 1].trim()
                             });
                         } else if (parts.length === 1) {
                             scheduleData.activities.push({ name: parts[0], time: 'N/A' });
                         }
                    }
               });
               return scheduleData;
           }, "Program Curent"); // Nume generic pentru fallback
          
          if (daySchedule && daySchedule.activities.length > 0) {
               data.days.push(daySchedule);
          }
          return data;
     }

     for (const link of tabLinks) {
          const dayName = await link.evaluate(el => el.innerText.trim());
          const tabId = await link.evaluate(el => el.dataset.tabId);
          if (!tabId || !dayName) continue;
          
          console.log(`🌀 Procesăm tab-ul de orar: "${dayName}"`);
          try {
               await link.click();
               await page.waitForSelector(`.page-tab[data-tab-id="${tabId}"].active`, { visible: true, timeout: 5000 });
               await wait(500); // Pauză

               const daySchedule = await page.evaluate((currentDayName) => {
                    const activeTabContent = document.querySelector('.page-tab.active');
                    if (!activeTabContent) return null;

                    const scheduleData = {
                         day: currentDayName,
                         title: activeTabContent.querySelector('h4')?.innerText.trim() || '',
                         activities: []
                    };
                    
                    activeTabContent.querySelectorAll('div[style*="border-left"]').forEach(activityEl => {
                         const textContent = activityEl.innerText.trim();
                         if (textContent) {
                             const parts = textContent.split('\n');
                             if (parts.length >= 2) {
                                 scheduleData.activities.push({
                                     name: parts.slice(0, -1).join(' '), // Totul în afară de ultimul rând
                                     time: parts[parts.length - 1].trim()
                                 });
                             } else if (parts.length === 1) {
                                 scheduleData.activities.push({ name: parts[0], time: 'N/A' });
                             }
                         }
                    });
                    return scheduleData;
               }, dayName); // Trimitem dayName în evaluate

               if (daySchedule && daySchedule.activities.length > 0) {
                    data.days.push(daySchedule);
               }
          } catch (e) {
               console.error(`❌ Eroare la procesarea tab-ului de orar "${dayName}": ${e.message}`);
          }
     }
     return data;
}


async function extractShopCategoryPage(page) {
    console.log("🛍️ Aplicăm extractorul specific pentru Categorie Shop...");
    return await page.evaluate(() => {
        const content = document.querySelector('#ajax-content') || document.body;
        const data = {
             pageType: 'ShopCategory',
             mainTitle: content.querySelector('h1')?.innerText.trim() || document.title,
             items: []
        };
        content.querySelectorAll('.article-list-item').forEach(itemEl => {
             const name = itemEl.querySelector('h3')?.innerText.trim();
             const priceEl = itemEl.querySelector('h4');
             if (name && priceEl) {
                 const originalPrice = priceEl.querySelector('.t-redstrike font, .t-redstrike')?.innerText.replace('lei', '').trim() || null;
                 const finalPrice = (originalPrice ? priceEl.innerText.replace(priceEl.querySelector('.t-redstrike').innerText, '') : priceEl.innerText).replace('lei', '').trim();

                 data.items.push({
                     name: name,
                     price: finalPrice,
                     originalPrice: originalPrice
                 });
             }
        });
        return data;
    });
}

async function extractServicesWizard(page) {
     console.log("🪄 Aplicăm extractorul specific pentru Services Wizard...");
     return await page.evaluate(() => {
          const data = {
               pageType: 'ServicesWizard',
               mainTitle: document.querySelector('.tiny-pagecover h1')?.innerText.trim() || document.title,
               introDescription: document.querySelector('.tiny-pagecover p')?.innerText.trim() || '',
               step1Title: document.querySelector('#services-wizard-step-configuration h2')?.innerText.trim() || '',
               step2Title: document.querySelector('#services-wizard-step-calendar h2')?.innerText.trim() || '',
               configurations: []
          };

          let wizardData = null;
          try {
               const scripts = Array.from(document.querySelectorAll('script'));
               const wizardScript = scripts.find(s => s.innerHTML.includes('_servicesWizard = JSON.parse'));
               if (wizardScript) {
                    const match = wizardScript.innerHTML.match(/_servicesWizard = JSON.parse\('(.+)'\);/);
                    if (match && match[1]) {
                         const decodedJsonString = match[1]
                             .replace(/\\'/g, "'")
                             .replace(/\\"/g, '"')
                             .replace(/\\n/g, '\n')
                             .replace(/\\r/g, '\r')
                             .replace(/\\t/g, '\t')
                             .replace(/\\\\/g, '\\');
                         wizardData = JSON.parse(decodedJsonString);
                    }
               }
          } catch (e) {
               console.error("Eroare la parsarea JSON-ului din Services Wizard:", e.message);
          }

          if (wizardData && wizardData.VoucherConfigurations) {
               wizardData.VoucherConfigurations.forEach(config => {
                    data.configurations.push({
                         id: config.Id,
                         name: config.Name,
                         shortDescription: config.ShortDescription,
                         description: config.Description?.replace(/<[^>]+>/g, ' ')
                    });
               });
          } else {
               document.querySelectorAll('.services-wizard-configuration').forEach(cardEl => {
                    data.configurations.push({
                         id: cardEl.dataset.id || '',
                         name: cardEl.querySelector('h3')?.innerText.trim() || 'Pachet necunoscut',
                         shortDescription: cardEl.querySelector('p')?.innerText.trim() || '',
                         description: ''
                    });
               });
          }

          return data;
     });
}


async function extractCardList(page) {
    return await page.evaluate(() => {
         const content = document.querySelector('#ajax-content') || document.body;
        const listData = { pageType: 'CardList', items: [] };
        content.querySelectorAll('.attactev-list .attactev, .article-list-item, .card-item, .item-box').forEach(card => {
            const nameElement = card.querySelector('h3, h2, .card-title, .item-title');
            const descriptionElement = card.querySelector('p, .card-text, .item-description');
            if (nameElement) {
                let link = card.querySelector('a')?.href || null;
                if (!link && card.closest('a')) {
                     link = card.closest('a').href;
                }
                if(!link) {
                     const onclickAttr = card.getAttribute('onclick') || card.closest('[onclick]')?.getAttribute('onclick');
                     if (onclickAttr) {
                         const linkMatch = onclickAttr.match(/'([^']+)'/);
                         if (linkMatch && linkMatch[1]) {
                             try { link = new URL(linkMatch[1], document.baseURI).href; } catch(e){}
                         }
                     }
                }
                listData.items.push({
                    name: nameElement.innerText.trim(),
                    description: descriptionElement?.innerText.trim() || '',
                    zone: card.querySelector('.attactev-label, .card-category, .item-zone')?.innerText.trim() || '',
                    link: link
                });
            }
        });
        return listData;
    });
}

// --- v2.9: Extractor îmbunătățit pentru pagini de detaliu/articole/legale ---
async function extractDetailPage(page) {
     return await page.evaluate(() => {
          const content = document.querySelector('#ajax-content') || document.body;
          const pageData = {
               pageType: 'DetailPage',
               mainTitle: content.querySelector('.pagecover h1, .tiny-pagecover h1, h1')?.innerText.trim() || document.title,
               introDescription: content.querySelector('.pagecover p, .tiny-pagecover p, h1 + p')?.innerText.trim() || '',
               subSections: []
          };

          let currentTitle = null;
          let currentDescription = '';

          // Selectori extinși pentru a include paginile legale și de parteneri
          const contentNodes = content.querySelectorAll(
                '#ajax-content > *, .element-content > *, .article-body > *, .htmlcontent.contained > *, .threecolmediaset-col > .element-content > *'
          );
          // Folosim #ajax-content sau body ca fallback dacă selectorii de mai sus nu returnează nimic
          const nodesToProcess = contentNodes.length ? contentNodes : (content.querySelector('#ajax-content > *') || content).childNodes;

          nodesToProcess.forEach(node => {
               if (node.nodeType === Node.ELEMENT_NODE) {
                    const tagName = node.tagName.toLowerCase();
                    // Ignorăm elementele care sunt clar zgomot
                    if (['script', 'style', 'button', 'a', 'img', 'form'].includes(tagName)) {
                         return;
                    }
                    const text = node.innerText?.trim();

                    if (!text || text.length < 5) return;

                    // Detectăm un nou titlu de secțiune
                    if (['h2', 'h3', 'h4'].includes(tagName) || (tagName === 'p' && node.querySelector('strong') && node.children.length === 1 && node.innerText.length < 150)) { // Titlurile sunt de obicei scurte
                         const titleCandidate = (node.querySelector('strong') ? node.querySelector('strong').innerText : text).trim();
                         // Verificăm dacă nu e doar un paragraf boldat
                         if (titleCandidate.length < 150) { 
                             if (currentTitle && currentDescription) {
                                 pageData.subSections.push({
                                     title: currentTitle,
                                     description: currentDescription.replace(/\s{2,}/g, ' ').trim()
                                 });
                             }
                             currentTitle = titleCandidate.replace(/:$/, '');
                             currentDescription = (tagName === 'p' ? text.replace(titleCandidate, '') : '');
                             return;
                         }
                    }

                    // Adăugăm la descrierea secțiunii curente
                    if (['p', 'ul', 'ol', 'div', 'table'].includes(tagName)) {
                         if (currentTitle) { // Adăugăm la secțiunea curentă
                             if (currentDescription) currentDescription += ' \n';
                             currentDescription += text;
                         } else if (!pageData.introDescription.includes(text)) { // Adăugăm la introducere
                             if (pageData.introDescription) pageData.introDescription += ' \n';
                             pageData.introDescription += text;
                         }
                    }
               } else if (node.nodeType === Node.TEXT_NODE && node.textContent?.trim() && node.textContent.trim().length > 5) {
                    // Adăugăm text orfan
                     if (currentTitle) {
                         if (currentDescription) currentDescription += ' \n';
                         currentDescription += node.textContent.trim();
                     } else if (!pageData.introDescription.includes(node.textContent.trim())) {
                         if (pageData.introDescription) pageData.introDescription += ' \n';
                         pageData.introDescription += node.textContent.trim();
                     }
               }
          });

          // Salvăm ultima secțiune rămasă
          if (currentTitle && currentDescription) {
               pageData.subSections.push({
                   title: currentTitle,
                   description: currentDescription.replace(/\s{2,}/g, ' ').trim()
               });
          }
          pageData.introDescription = pageData.introDescription.replace(/\s{2,}/g, ' ').trim();

          return pageData;
     });
}

async function extractFaqPage(page) {
    return await page.evaluate(() => {
        const content = document.querySelector('#ajax-content') || document.body;
        const faqData = {
            pageType: 'FAQ',
            mainTitle: content.querySelector('.pagecover h1, h1')?.innerText.trim() || 'Întrebări Frecvente',
            faqCategories: []
        };
        const faqContainers = content.querySelectorAll('.accordion, .faq-section, .questions-list');
        const rootContainer = faqContainers.length > 0 ? Array.from(faqContainers) : [content];

        rootContainer.forEach(group => {
            const categoryTitleElement = group.querySelector('h2, h3');
            const category = {
                title: categoryTitleElement?.innerText.trim() || 'General',
                questions: []
            };

            group.querySelectorAll('.accordion-elem, .faq-item, dt').forEach(qElement => {
                 let questionText, answerText;
                 let answerElement;

                 const qHeadline = qElement.querySelector('.accordion-elem-headline-title, .faq-question, dt');
                 if (qElement.tagName === 'DT') {
                      answerElement = qElement.nextElementSibling;
                      if (answerElement && answerElement.tagName !== 'DD') answerElement = null;
                 } else {
                      answerElement = qElement.querySelector('.accordion-elem-body, .faq-answer, dd');
                 }

                 if (qHeadline && answerElement) {
                      questionText = qHeadline.innerText.trim();
                      answerText = answerElement.innerText.trim().replace(/\s{2,}/g, ' ');
                 }

                 if (questionText && answerText) {
                    category.questions.push({
                        question: questionText,
                        answer: answerText,
                    });
                 }
            });
            
            if (category.questions.length > 0) {
                 const existingCategory = faqData.faqCategories.find(c => c.title === category.title);
                 if (existingCategory) {
                      existingCategory.questions.push(...category.questions);
                 } else {
                      faqData.faqCategories.push(category);
                 }
            }
        });
        return faqData;
    });
}

async function extractGenericText(page) {
     return await page.evaluate(() => {
          const content = document.querySelector('#ajax-content') || document.body;
          const title = content.querySelector('h1')?.innerText.trim() || document.title;
          let combinedText = '';
          const mainBlocks = content.querySelectorAll('h1, h2, h3, h4, p, ul, ol, table, pre, .content-block, .text-section, div:not([class*="col-"] > div):not(:has(*))');

          mainBlocks.forEach(block => {
               const style = window.getComputedStyle(block);
               if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
                    return;
               }
               const text = block.innerText?.trim();
               if (text) {
                    combinedText += text + '\n\n';
               }
          });

          return {
               pageType: 'Generic',
               title: title,
               text: combinedText.replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim()
          };
     });
}

// --- v3.2: MODIFICATĂ (eliminat filtrul pentru pagina principală) ---
async function extractInternalLinks(page, baseUrl) {
    const baseOrigin = new URL(baseUrl).origin;
    return await page.evaluate((origin) => {
        const uniqueLinks = new Set();
        
        // 1. Extragem link-urile din tag-uri <a>
        document.querySelectorAll('a[href]').forEach(a => {
            try {
                 let absoluteUrl;
                 const href = a.getAttribute('href');
                 if (!href || href.startsWith('mailto:') || href.startsWith('tel:') || href.startsWith('#')) return;
                 
                 if(href.startsWith('/')) {
                      absoluteUrl = origin + href;
                 } else {
                      absoluteUrl = new URL(href, document.baseURI).href;
                 }
                 const cleanedUrl = absoluteUrl.split('#')[0].split('?')[0];
                 if (
                     cleanedUrl.startsWith(origin) &&
                     !cleanedUrl.includes('/mytherme/') &&
                     !cleanedUrl.endsWith('/feed') &&
                     !cleanedUrl.match(/\.(pdf|docx?|xlsx?|pptx?|zip|rar|jpg|jpeg|png|gif|svg|webp|mp4|mov|avi|css|js)$/i) &&
                     !cleanedUrl.includes('cdn.mytherme.app') &&
                     !cleanedUrl.includes('google.com/maps')
                 ) {
                     uniqueLinks.add(cleanedUrl);
                 }
            } catch (e) { /* Ignoră link-urile <a> invalide */ }
        });

        // 2. Extragem link-urile din atribute [onclick]
        document.querySelectorAll('[onclick]').forEach(el => {
             try {
                 const onclickAttr = el.getAttribute('onclick');
                 // Căutăm ceva de genul location.href = '/link'
                 const linkMatch = onclickAttr.match(/location\.href\s*=\s*'([^']+)'/);
                  if (linkMatch && linkMatch[1]) {
                       let href = linkMatch[1];
                       let absoluteUrl;
                       if(href.startsWith('/')) {
                            absoluteUrl = origin + href;
                       } else {
                            absoluteUrl = new URL(href, document.baseURI).href;
                       }
                       const cleanedUrl = absoluteUrl.split('#')[0].split('?')[0];
                       // Aplicăm aceleași filtre
                       if (
                           cleanedUrl.startsWith(origin) &&
                           !cleanedUrl.includes('/mytherme/') &&
                           !cleanedUrl.endsWith('/feed') &&
                           !cleanedUrl.match(/\.(pdf|docx?|xlsx?|pptx?|zip|rar|jpg|jpeg|png|gif|svg|webp|mp4|mov|avi|css|js)$/i) &&
                           !cleanedUrl.includes('cdn.mytherme.app') &&
                           !cleanedUrl.includes('google.com/maps')
                       ) {
                           uniqueLinks.add(cleanedUrl);
                       }
                  }
             } catch(e) { /* Ignoră atributele [onclick] invalide */ }
        });

        return Array.from(uniqueLinks);
    }, baseOrigin);
}

// -----------------------------------------------------------------------------
// SECȚIUNEA 3: PROCESAREA DATELOR STRUCTURATE ÎN FRAGMENTE (CHUNKS)
// -----------------------------------------------------------------------------

// --- v3.4: FUNCȚIE CRITICĂ MODIFICATĂ ---
// Am adăugat logica de a verifica flag-ul 'SINGLE_PRICE'
// pentru a formata corect prețurile simple (prosop, etc.)
function processPageDataIntoChunks(url, pageData, maxChunkLength = 500) {
    const chunks = [];
    const baseChunk = {
        source: url,
        page_title: pageData.mainTitle || pageData.title || new URL(url).pathname.split('/').filter(Boolean).pop() || 'Pagina Principală'
    };

    const splitText = (text, maxLength) => {
         const textWithPeriods = text.replace(/\n\n/g, '. ');
         // Împarte în propoziții SAU la newline, păstrând delimitatorii
         const sentences = text.match( /[^\.!\?\n]+[\.!\?\n]?/g ) || [text];
         let currentChunk = '';
         const resultChunks = [];
         for (const sentence of sentences) {
              if (!sentence) continue;
              const sentenceTrimmed = sentence.trim();
              if (!sentenceTrimmed) continue;
              if ((currentChunk + ' ' + sentenceTrimmed).length <= maxLength) {
                   currentChunk += (currentChunk ? ' ' : '') + sentenceTrimmed;
              } else {
                   if (currentChunk) resultChunks.push(currentChunk.trim());
                   if (sentenceTrimmed.length > maxLength) {
                       for(let i = 0; i < sentenceTrimmed.length; i += maxLength) {
                            resultChunks.push(sentenceTrimmed.substring(i, i + maxLength));
                       }
                       currentChunk = '';
                   } else {
                       currentChunk = sentenceTrimmed;
                   }
              }
         }
         if (currentChunk) resultChunks.push(currentChunk.trim());
         // Filtrăm chunk-urile foarte scurte care pot apărea din cauza împărțirii
         return resultChunks.filter(c => c.length > 10);
    };


    switch (pageData.pageType) {
        case 'Homepage':
            pageData.mainCarousel?.forEach(item => {
                if(item.title || item.description) {
                    chunks.push({ ...baseChunk, section_title: "Carousel Principal", text: `Titlu: ${item.title}. Descriere: ${item.description}`.trim() });
                }
            });
            pageData.contentBlocks?.forEach(item => {
                 if(item.title || item.description) {
                    chunks.push({ ...baseChunk, section_title: item.title, text: `Secțiune: ${item.title}. Descriere: ${item.description}`.trim() });
                 }
            });
            break;

        case 'Prices':
            for (const zoneName in pageData.zones) {
                let currentText = `Prețuri pentru zona ${zoneName}:\n`;
                let noteText = '';
                pageData.zones[zoneName].forEach(item => {
                    if (item.notes) {
                         noteText += item.notes + ' ';
                         return;
                    }
                    if(item.type && item.duration) {
                         let priceLine;
                         // --- ÎNCEPUT BLOC MODIFICAT v3.4 ---
                         // Verificăm flag-ul 'SINGLE_PRICE' setat de extractor
                         if (item.friSunPrice === 'SINGLE_PRICE') {
                            // Este un preț simplu (ex: Închiriere prosop)
                            // Ignorăm 'duration' (care e 'N/A')
                            priceLine = `- ${item.type}: ${item.monThuPrice} lei.\n`;
                         } else {
                            // Este un preț standard (L-J / V-D)
                            priceLine = `- ${item.duration} (${item.type}): ${item.monThuPrice} (Luni-Joi) / ${item.friSunPrice} (Vineri-Duminică).\n`;
                         }
                         // --- SFÂRȘIT BLOC MODIFICAT v3.4 ---
                         
                         if ((currentText + priceLine).length > maxChunkLength) {
                             chunks.push({ ...baseChunk, section_title: `Prețuri ${zoneName}`, text: currentText.trim() });
                             currentText = `Prețuri pentru zona ${zoneName} (continuare):\n` + priceLine;
                         } else {
                             currentText += priceLine;
                         }
                    }
                });
                if (noteText) {
                    currentText += `\nNote: ${noteText.trim()}\n`;
                }
                if (currentText.length > `Prețuri pentru zona ${zoneName}:\n`.length + 5) {
                    chunks.push({ ...baseChunk, section_title: `Prețuri ${zoneName}`, text: currentText.trim() });
                }
            }
            break;

        case 'OpeningHours':
             pageData.zones?.forEach(zone => {
                 let text = `Program pentru zona ${zone.name}:\n`;
                 zone.schedule?.forEach(item => {
                      text += `- ${item.days}: ${item.open} - ${item.close}\n`;
                 });
                 if (zone.notes) {
                      text += `Notă: ${zone.notes}\n`;
                 }
                 chunks.push({ ...baseChunk, section_title: `Program ${zone.name}`, text: text.trim() });
             });
             break;
        
        case 'ActivitiesSchedule':
             pageData.days?.forEach(day => {
                 let text = `Program activități pentru ${day.day}`;
                 if (day.title) text += ` (${day.title})`;
                 text += ':\n';
                 let currentText = text;
                 day.activities.forEach(activity => {
                      const activityLine = `- ${activity.name}: ${activity.time}\n`;
                      if ((currentText + activityLine).length > maxChunkLength) {
                           chunks.push({ ...baseChunk, section_title: `Orar ${day.day}`, text: currentText.trim() });
                           currentText = `Orar ${day.day} (continuare):\n` + activityLine;
                      } else {
                           currentText += activityLine;
                      }
                 });
                 if (currentText.length > text.length) {
                      chunks.push({ ...baseChunk, section_title: `Orar ${day.day}`, text: currentText.trim() });
                 }
             });
             break;

        case 'ShopCategory':
             pageData.items?.forEach(item => {
                 let text = `Produs: ${item.name}. Preț: ${item.price} lei.`;
                 if (item.originalPrice) {
                      text += ` (Preț original: ${item.originalPrice} lei).`;
                 }
                 chunks.push({ ...baseChunk, section_title: baseChunk.page_title, text: text.trim() });
             });
             break;
        
        case 'ServicesWizard':
             let introText = `${pageData.mainTitle}. ${pageData.introDescription} ${pageData.step1Title}`;
             chunks.push({ ...baseChunk, section_title: pageData.mainTitle, text: introText.trim().replace(/\s{2,}/g, ' ') });

             pageData.configurations?.forEach(config => {
                 let configText = `Pachet Aniversare: ${config.name}. ${config.shortDescription || ''} ${config.description || ''}`;
                 splitText(configText.replace(/\s{2,}/g, ' '), maxChunkLength).forEach((textPart, index) => {
                     chunks.push({
                         ...baseChunk,
                         section_title: index === 0 ? config.name : `${config.name} (partea ${index + 1})`,
                         text: textPart
                     });
                 });
             });
             if (pageData.step2Title) {
                  chunks.push({ ...baseChunk, section_title: "Pasul 2", text: pageData.step2Title });
             }
             break;

        case 'CardList':
            pageData.items?.forEach(item => {
                 let text = `${item.name}.`;
                 if(item.zone) text += ` Zonă: ${item.zone}.`;
                 if(item.description) text += ` Descriere: ${item.description}`;
                 chunks.push({ ...baseChunk, section_title: "Listă Elemente", text: text.trim() });
            });
            break;

        case 'DetailPage':
            if (pageData.introDescription) {
                 splitText(pageData.introDescription, maxChunkLength).forEach((textPart, index) => {
                     chunks.push({
                         ...baseChunk,
                         section_title: index === 0 ? (pageData.mainTitle || baseChunk.page_title) : `${pageData.mainTitle || baseChunk.page_title} (partea ${index + 1})`,
                         text: textPart
                     });
                 });
            }
            pageData.subSections?.forEach(section => {
                 if(section.title && section.description) {
                     splitText(section.description, maxChunkLength).forEach((textPart, index) => {
                         chunks.push({
                             ...baseChunk,
                             section_title: index === 0 ? section.title : `${section.title} (partea ${index + 1})`,
                             text: textPart
                         });
                     });
                 }
            });
            break;

        case 'FAQ':
            pageData.faqCategories?.forEach(category => {
                 category.questions?.forEach(qa => {
                      const combinedQA = `Întrebare: ${qa.question}\nRăspuns: ${qa.answer}`;
                      splitText(combinedQA, maxChunkLength).forEach((textPart, index) => {
                           chunks.push({
                               ...baseChunk,
                               section_title: category.title || "FAQ General",
                               text: index === 0 ? textPart : `(Continuare Î/R) ${textPart}`
                           });
                      });
                 });
            });
            break;

        case 'Generic':
             if (pageData.text) {
                  splitText(pageData.text, maxChunkLength).forEach((textPart, index) => {
                       chunks.push({
                           ...baseChunk,
                           section_title: index === 0 ? (pageData.title || baseChunk.page_title) : `${pageData.title || baseChunk.page_title} (partea ${index + 1})`,
                           text: textPart
                       });
                  });
             }
             break;

        default:
            console.warn(`Tip de pagină necunoscut sau date lipsă pentru chunking: ${pageData.pageType || 'N/A'}`);
            try {
                 const fallbackText = JSON.stringify(pageData);
                 splitText(fallbackText, maxChunkLength).forEach((textPart, index) => {
                     chunks.push({ ...baseChunk, text: textPart });
                 });
            } catch(e) {
                 console.error("Nu s-a putut serializa pageData pentru chunk fallback.");
            }
    }
    // Filtrăm chunk-urile goale care ar putea apărea accidental
    return chunks.filter(chunk => chunk.text && chunk.text.trim().length > 10);
}


// -----------------------------------------------------------------------------
// BLOCUL PRINCIPAL DE EXECUȚIE (CRAWLER)
// -----------------------------------------------------------------------------

(async () => {
    console.log("🚀 Se pornește Crawler-ul autonom pentru Therme...");
    let browser;
    try {
         browser = await puppeteer.launch({
              headless: "new",
              defaultViewport: null,
              args: [
                   '--no-sandbox',
                   '--disable-setuid-sandbox',
                   '--disable-dev-shm-usage',
                   '--disable-accelerated-2d-canvas',
                   '--no-first-run',
                   '--no-zygote',
                   '--disable-gpu'
              ]
         });
    } catch (launchError) {
         console.error(`❌ Eroare la lansarea browser-ului: ${launchError.message}. Verifică instalarea Puppeteer.`);
         return;
    }

    const page = await browser.newPage();
    await page.setUserAgent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36");
    page.setDefaultNavigationTimeout(120000); // 2 minute

    const allChunks = [];
    const pagesToVisit = [startingUrl];
    const visitedPages = new Set();
    const failedPages = new Set();
    let visitedCount = 0;
    const maxPages = 500; // O limită maximă de pagini vizitate

    try {
         // v2.8: Am schimbat 'networkidle2' cu 'domcontentloaded'
         await page.goto(startingUrl, { waitUntil: 'domcontentloaded', timeout: 90000 });
         await acceptCookies(page);
    } catch (initialError) {
         console.error(`❌ Eroare la încărcarea paginii inițiale ${startingUrl}: ${initialError.message}`);
         await browser.close();
         return;
    }


    while (pagesToVisit.length > 0 && visitedCount < maxPages) {
        const url = pagesToVisit.shift();
        if (visitedPages.has(url) || failedPages.has(url)) continue;

        visitedCount++;
        visitedPages.add(url);
        
        // v3.1: Actualizăm log-ul pentru a fi mai clar
        const totalPagesFound = visitedPages.size + pagesToVisit.length;
        console.log(`\n--- [${visitedCount}/${totalPagesFound}] Procesăm URL: ${url} (${pagesToVisit.length} rămase) ---`);

        try {
            if (page.url() !== url) {
                 // v2.8: Folosim 'domcontentloaded' și aici
                 await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 90000 });
            }
             // Selector de așteptare mai cuprinzător
             await page.waitForSelector(
                   "#ajax-content, .pagecover, .tiny-pagecover, .whours-container, .pricelist, .accordion, .attactev-list, .services-wizard, .article-list-item, .htmlcontent.contained", 
                   { timeout: 20000 }
             );
             await autoScroll(page);
             
             // --- v3.1: ORDINEA CORECTATĂ ---
             
             // 1. Mai întâi extragem link-urile, cât timp pagina este intactă (cu nav/footer)
             const newLinks = await extractInternalLinks(page, startingUrl);
             let addedLinks = 0;
             newLinks.forEach(link => {
                 if (!visitedPages.has(link) && !failedPages.has(link) && !pagesToVisit.includes(link)) {
                     pagesToVisit.push(link);
                     addedLinks++;
                 }
             });
             if (addedLinks > 0) console.log(`+ ${addedLinks} link-uri noi adăugate în coadă.`);
             
             // Afișăm numărul total de link-uri rămase DUPĂ adăugare
             console.log(`= ${pagesToVisit.length} link-uri rămase în coadă.`);

             // 2. Abia acum curățăm zgomotul (nav, footer etc.)
             await cleanPageNoise(page);
             
             let extractedData = null;

            // 3. Rulăm dispecerul pe pagina curățată
            if (await page.$('.whours-container')) {
                 console.log("🕵️ Detectat: Pagină de Program.");
                 extractedData = await extractOpeningHours(page);
            } else if (await page.$('.page-tabs-container') && (await page.$('.htmlcontent[data-tab-id]') || await page.$('.schedules-list'))) { // Orar Activități
                 console.log("🕵️ Detectat: Pagină Orar Activități (cu tab-uri).");
                 extractedData = await extractActivitiesSchedule(page);
            } else if (await page.$('.pricelist')) { // Prețuri
                 console.log("🕵️ Detectat: Pagină de Tarife.");
                 extractedData = await extractDetailedTarife(page);
            } else if (await page.$('.services-wizard')) { // Wizard Servicii
                 console.log("🕵️ Detectat: Pagină Services Wizard.");
                 extractedData = await extractServicesWizard(page);
            } else if (await page.$('.shop-highlight') && await page.$('.article-list-item')) { // Pagini Shop
                 console.log("🕵️ Detectat: Pagină Categorie Shop.");
                 extractedData = await extractShopCategoryPage(page);
            } else if (await page.$('.accordion, .faq-section')) { // FAQ
                 console.log("🕵️ Detectat: Pagină FAQ.");
                 extractedData = await extractFaqPage(page);
            } else if (await page.$('.attactev-list, .article-list, .card-item, .item-box')) { // Liste (Activități, Evenimente)
                 console.log(`🕵️ Detectat: Pagină tip Listă (Activități/Evenimente).`);
                 extractedData = await extractCardList(page);
            } else if (await page.$('.pagecover, .tiny-pagecover, article h1, .htmlcontent.contained, .threecolmediaset')) { // Pagini de detaliu (Articole, Atracții, Legale)
                 console.log(`🕵️ Detectat: Pagină de Detaliu/Articol/Legală.`);
                 extractedData = await extractDetailPage(page);
            } else {
                 console.log(`⚠️ Fallback: Extragere generică de text îmbunătățită.`);
                 extractedData = await extractGenericText(page);
            }

            if (extractedData) {
                 const pageChunks = processPageDataIntoChunks(url, extractedData);
                 if (pageChunks.length > 0) {
                      allChunks.push(...pageChunks);
                      console.log(`✅ Extras și procesat în ${pageChunks.length} fragmente (chunks). Total: ${allChunks.length}`);
                 } else {
                      console.log("⚠️ Nu s-au generat fragmente pentru această pagină, deși datele au fost extrase.");
                 }
            } else {
                 console.log("⚠️ Nu s-au putut extrage date structurate pentru această pagină.");
            }

        } catch (err) {
            console.error(`❌ Eroare la procesarea ${url}: ${err.message}`);
             failedPages.add(url);
        }
         // --- CORECTAT AICI (v3.0) ---
         // Înlocuim page.waitForTimeout cu noua sintaxă
         await wait(500 + Math.random() * 500);
    }

    if (visitedCount >= maxPages) {
         console.warn(`⚠️ Limita de ${maxPages} pagini vizitate a fost atinsă.`);
    }

    await browser.close();

    if (allChunks.length === 0) {
        console.log("\n❌ Crawler-ul a terminat, dar nu a extras niciun fragment valid.");
        return;
    }

    const uniqueChunks = [];
    const seenChunks = new Set();
    for (const chunk of allChunks) {
        const key = `${chunk.source}|${chunk.text}`;
        if (!seenChunks.has(key)) {
            uniqueChunks.push(chunk);
            seenChunks.add(key);
        }
    }
    const duplicatesRemoved = allChunks.length - uniqueChunks.length;
    if (duplicatesRemoved > 0) {
         console.log(`ℹ️ Eliminat ${duplicatesRemoved} fragmente duplicate.`);
    }


    try {
        const stream = fs.createWriteStream(CHUNK_OUTPUT_FILE, { encoding: 'utf-8' });
        uniqueChunks.forEach(c => stream.write(JSON.stringify(c, null, 0) + '\n'));
        stream.end();
        console.log(`\n💾 Salvat ${uniqueChunks.length} fragmente unice în: ${CHUNK_OUTPUT_FILE}`);
    } catch (writeError) {
         console.error(`❌ Eroare la scrierea fișierului ${CHUNK_OUTPUT_FILE}: ${writeError.message}`);
    }


    console.log("\n🎉 Crawler-ul a fost finalizat!");
})();