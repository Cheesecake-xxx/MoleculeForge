import { chromium } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';
const browser=await chromium.launch({channel:'msedge',headless:true,args:['--enable-webgl','--use-gl=angle','--use-angle=swiftshader']});
const page=await browser.newPage({viewport:{width:1512,height:1100}});
const errors=[];page.on('pageerror',e=>(errors.push(e.message),console.log('PAGEERROR',e.stack)));
page.on('console',m=>{if(m.type()==='error')console.log('CONSOLE',m.text().slice(0,400))});
try{
 await page.goto('http://127.0.0.1:8000',{waitUntil:'networkidle',timeout:60000});
 await page.getByRole('button',{name:'保存并更新 3D'}).waitFor();
 await page.waitForFunction(()=>!document.querySelector('button.primary')?.disabled,{timeout:60000});
 await page.locator('.mol-view canvas').waitFor({timeout:30000});
 console.log('INITIAL',await page.locator('.prediction-value').innerText());
 mkdirSync('../artifacts',{recursive:true});
 await page.screenshot({path:'../artifacts/workbench.png',fullPage:true});
 await page.getByRole('button',{name:'乙醇 Ethanol'}).click();
 await page.waitForFunction(()=>!document.querySelector('button.primary')?.disabled);
 await page.locator('#smiles').fill('CCCCO');
 await page.getByRole('button',{name:'载入编辑器'}).click();
 await page.waitForFunction(()=>document.querySelector('.dirty')?.textContent?.includes('已修改'));
 await page.getByRole('button',{name:'保存并更新 3D'}).click();
 await page.waitForFunction(()=>document.querySelectorAll('.history-items button').length===2);
 await page.locator('.mol-view canvas').waitFor();
 await page.getByRole('button',{name:'运行 AI 预测'}).click();
 await page.waitForFunction(()=>document.querySelector('.prediction-value')?.textContent?.trim()!=='—logS');
 console.log('EDITED',await page.locator('.prediction-value').innerText());
 await page.screenshot({path:'../artifacts/comparison.png',fullPage:true});
 await page.getByTitle('恢复上一个版本').click();
 await page.waitForFunction(()=>document.querySelector('#smiles')?.value==='CCO');
 // Modify the rendered oxygen atom directly using Ketcher's nitrogen tool.
 const oxygen=page.locator('.editor-wrap svg text').filter({hasText:/^O$/});
 const atom=await oxygen.boundingBox();
 if(!atom)throw new Error('Rendered oxygen atom missing');
 await page.locator('.editor-wrap').getByText('N',{exact:true}).click();
 await page.mouse.click(atom.x+atom.width/2,atom.y+atom.height/2);
 await page.waitForFunction(()=>!!document.querySelector('.dirty'));
 await page.getByRole('button',{name:'保存并更新 3D'}).click();
 await page.waitForFunction(()=>document.querySelector('#smiles')?.value==='CCN');
 await page.locator('.mol-view canvas').waitFor();
 await page.getByRole('button',{name:'运行 AI 预测'}).click();
 await page.waitForFunction(()=>document.querySelector('.prediction-value')?.textContent?.trim()!=='—logS');
 console.log('DIRECT ATOM EDIT: ethanol oxygen → nitrogen; ethylamine prediction',await page.locator('.prediction-value').innerText());
 if(errors.length)throw new Error(errors.join('\n'));
 console.log('PASS: preset → editor import → save → 3D canvas → CPU inference → comparison → restore → direct atom edit');
}catch(e){await page.screenshot({path:'../artifacts/failure.png',fullPage:true}).catch(()=>{});writeFileSync('../artifacts/page.html',await page.content());console.log('ERRORS',errors);throw e}
finally{await browser.close()}

