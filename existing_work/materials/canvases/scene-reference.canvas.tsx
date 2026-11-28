import { Divider, H1, H2, Select, Stack, Table, Text, useCanvasState } from 'cursor/canvas';

type Row = { name: string; original: number[]; reference: number[]; estimated: number[]; recognized: number; attempted: number; frameCount: number };
const rows: Row[] = [{"name":"all","original":[8.527676205130904,1.1239738285087209],"reference":[7.636580472426126,1.8040904048378803],"estimated":[7.827810730381846,1.9321724480803],"recognized":332,"attempted":373,"frameCount":5412},{"name":"seq01","original":[1.925576580792438,0.5234806031204782],"reference":[2.687095454603261,0.8368740039319262],"estimated":[3.4092732626912308,1.0454523306216932],"recognized":40,"attempted":41,"frameCount":601},{"name":"seq02","original":[2.091490776741936,0.23359033652517602],"reference":[3.2632383015938493,0.4403650914651764],"estimated":[2.731467450390129,0.8370899762545331],"recognized":41,"attempted":41,"frameCount":600},{"name":"seq03","original":[1.706203093788918,0.5027117987288356],"reference":[6.692643351027468,2.4846160316129593],"estimated":[7.450715778644048,1.5893826245664526],"recognized":35,"attempted":41,"frameCount":601},{"name":"seq04","original":[2.868602658571249,0.8344304022469118],"reference":[7.972394610787055,3.524662415780074],"estimated":[9.305378498409063,4.404102663565093],"recognized":32,"attempted":42,"frameCount":602},{"name":"seq05","original":[2.146144197251752,0.447797989478975],"reference":[4.621447610936936,1.4896858165355968],"estimated":[4.520138705890307,1.3234914128477757],"recognized":37,"attempted":42,"frameCount":602},{"name":"seq06","original":[1.7324043259861017,0.4653038420302577],"reference":[4.431463170140471,0.5977147117051049],"estimated":[3.6349375995229463,0.6697038292193429],"recognized":41,"attempted":41,"frameCount":601},{"name":"seq07","original":[1.3906274375695487,0.6971493712697476],"reference":[2.8863575956332572,0.8622628325403966],"estimated":[2.380802018333143,0.7429814216849064],"recognized":42,"attempted":42,"frameCount":602},{"name":"seq08","original":[1.994625567185698,0.5813535118915143],"reference":[1.9782628701380256,1.1374941002500392],"estimated":[2.0687762259217544,1.0952841142174154],"recognized":42,"attempted":42,"frameCount":602},{"name":"seq10","original":[24.941706336983085,2.975698014277647],"reference":[18.588798251881816,2.2752664408556407],"estimated":[18.62298225049197,2.4317819431359107],"recognized":22,"attempted":41,"frameCount":601}];
const fmt = (x: number,d: number) => x.toFixed(d).replace('.', ',');

export default function SceneAnchors() {
  const [name,setName] = useCanvasState('target', 'all');
  const run = rows.find(x => x.name === name) || rows[0];
  const label = (key:string) => key === 'all' ? 'Все девять записей' : key;
  const scores = (title:string, values:number[]) => [title,fmt(values[0],2),fmt(values[1],3)];
  return <Stack gap={14}>
    <H1>Может ли знакомая сцена уточнить движение камеры?</H1>
    <Text>Карту собрали по стереозаписи seq09. Сравнение выполнено на девяти других записях с эталоном, по всем кадрам каждой из них.</Text>
    <H2>Траектория после привязки к карте</H2>
    <Select value={name} onChange={setName} options={rows.map(x => ({value:x.name,label:label(x.name)}))}/>
    <Table headers={['Как получена траектория','RMSE положения, мм','RMSE ориентации, °']} rows={[
      scores('Исходный граф SIFT',run.original),
      scores('Граф + карта с известными позами seq09',run.reference),
      scores('Граф + карта с оценёнными позами seq09',run.estimated)
    ]}/>
    <Text>В оценке {run.frameCount} кадров. По карте с известными позами распознано {run.recognized} из {run.attempted} отобранных ключевых кадров. Совмещение с эталоном выполнено отдельно для каждой записи при масштабе 1.</Text>
    <Divider/>
    <H2>От царапины на подбородке до уголка пластинки на плече</H2>
    <Table headers={['Запись','Пригодных стереопар','Расстояние, см']} rows={[
      ['seq01','6 из 25','30,12'], ['seq02','10 из 25','30,03']
    ]}/>
    <Text>Разница между измерениями составила 0,9 мм. Физическая длина неизвестна. Известные траектории использовались при поиске меток и построении 3D-точек.</Text>
    <H2>Расстояние между двумя верхними метками панели</H2>
    <Table headers={['Запись','Измерение','Расстояние, см']} rows={[
      ['seq09','8 ракурсов, известные позы','36,11'],
      ['seq09','Медиана 7 стереопар','36,22'],
      ['seq19','Медиана 8 стереопар','36,19'],
      ['seq02','5 ракурсов, одна метка только слева','36,80']
    ]}/>
    <Text>На seq02 расхождение с наблюдениями составило 2,73 пикселя, на seq09 — 0,42. Физического промера панели нет. Для привязки траекторий использовались автоматически найденные точки по всей сцене.</Text>
  </Stack>;
}
