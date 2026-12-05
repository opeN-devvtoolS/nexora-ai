# Maple Corner Grocery inventory guide

## Inventory checks

Record sellable units received during the day in the inventory log. At
closing, count remaining sellable stock and record any difference in the
shift log. Ask the duty manager to review a delivery discrepancy before
accepting the disputed units into sellable stock.

A product needs restocking when its closing stock is at or below its
reorder point. Mark it `restock` in the daily log. Closing stock above the
reorder point is marked `ok`. The reorder point and target stock for each
SKU are in `grocery_catalog.json`. The target stock is the level staff aim
to reach when replenishing a product.

For products with expiry dates, use first-expiring, first-out rotation. Put
earlier expiration dates at the front when refilling the shelf. Set aside
damaged or expired goods and record them in the shift log.

## Daily inventory CSV

`grocery_inventory.csv` contains synthetic records for one store. Each row
describes one SKU on one calendar date. All prices and gross sales revenue
are in Pakistani rupees (PKR). Profit requires additional cost data.

| Field | Meaning |
| --- | --- |
| `date`, `sku` | Calendar date and product code, which together identify a row |
| `product_name`, `category` | Shelf label and merchandise category |
| `day_type` | Weekday or weekend |
| `promotion` | Whether the SKU was on promotion that day |
| `selling_price_pkr` | Actual selling price per unit, including any promotional discount |
| `opening_stock`, `received_units` | Units on hand at opening and sellable units added that day |
| `units_sold` | Units actually sold, limited by available stock |
| `closing_stock` | Opening stock plus received units minus units sold |
| `revenue_pkr` | Units sold multiplied by actual unit selling price |
| `reorder_point`, `restock_status` | Threshold and recorded end-of-day restock label |

## Before-sales inputs for supervised learning

Use SKU, day type, promotion, selling price, opening stock, and received
units when their values are known for the scenario. A restock classifier
can also use the catalog reorder point. Keep closing stock and revenue out
of both tasks because they are calculated after sales. Keep units sold out
of the classifier and restock status out of the sales model. A sales
prediction using these inputs estimates units sold for the supplied
scenario. Stockouts can make recorded sales lower than customer demand.

## Receiving a delivery after the cutoff

Use the receiving desk clock to decide which day's log owns a delivery. When a vehicle
arrives after the inventory cutoff, enter its arrival in the shift notes with the supplier
name and the affected products. The incoming shift checks and counts the goods before
posting receipts to its own inventory log. Leave the earlier day's received units as
counted at cutoff.

When a driver and a clerk record different arrival times, the duty manager checks the desk
log. The handover should say who has the delivery slip and which entries still need
review. A late arrival alone does not establish how many units arrived.

## Damaged packaging and accepting a delivery

At the receiving desk, separate damage to the outer shipping carton from damage to a
retail pack. A crushed outer carton may be accepted if the duty manager examines every
enclosed retail pack, confirms that each seal and label is intact, and signs the delivery
slip. Put the manager's initials beside the affected line so the next shift can trace the
decision.

Set aside leaking packs and produce in damaged crates for the duty manager. Record the
supplier, item and observed damage in the shift log. Keep the disputed quantity out of
sellable receipts until a decision has been recorded. A driver's signature confirms the
conversation took place. Only the manager can release a disputed delivery.

## Shelf labels and promotional prices

The shelf lead keeps the regular label facing the customer during a checkout promotion.
The promotional sign should identify the participating products and the start and end
dates. Before opening, the cashier checks a participating pack at the till and records the
result on the promotion sheet. If the price differs from the offer, call the duty manager
before advertising that checkout lane as ready.

At the end of the offer, remove the dated display sign and hand the promotion sheet to the
next cashier. If a customer later asks what they paid on a particular day, use the daily
selling price for that product. The regular catalog price describes the usual price and
may differ from that day's receipt.

## Counting a shelf discrepancy

When the physical count differs from the worksheet, ask a second colleague to count
independently. Count the sales shelf, its display stand and any sellable stock in the back
room. The second colleague writes down their count before looking at the first figure.
Check whether an unopened case was entered as one retail unit and whether a display moved
during the count.

If the two checks still disagree, leave the worksheet open for the duty manager. The
handover records the SKU, both observations and the locations checked. A missing shelf
label or an empty display alone gives no basis for changing units sold.

## Tracing a product with two pack sizes

Use the product code and pack size printed on the shelf card when moving goods between
bays. Two packs can share a brand and product name while having different stock codes.
Match the retail pack to the catalog entry before attaching the card. If a card has faded,
take the pack and the card to the shelf lead and request a replacement.

When recording a problem, write the pack size as well as the product name. A later shift
can then tell whether the note concerned a single bottle or a multipack. A change of shelf
location leaves the product code and the day's opening balance intact.

## Moving stock to an entrance display

The colleague building a display writes the SKU, original bay and new location on the
display sheet. Keep a copy at the receiving desk until the display comes down. Goods moved
from a shelf to an entrance stand are already in the store's inventory. Include both
locations when counting the product and use the same retail unit in each location.

At close, send one colleague to count the stand while the shelf lead counts the ordinary
bay. Confirm that neither colleague has counted the other location before signing the
worksheet. Strike the stand off the location sheet when the remaining packs go back to
their usual shelf.

## Managing a customer hold

A verbal request to put a product aside goes on the customer hold slip. Write the product
code, pack size and collection shift on the slip and keep the pack in the marked hold
tray. The cashier records a sale only when the customer completes checkout. The closing
count includes a sellable pack in the hold tray while the store still owns it.

If the collection shift passes, the shelf lead checks the slip with the cashier before
returning the pack to the shelf. Record the release in the shift notes so another
colleague does not promise the same pack to a second customer.

## Closing handover and unresolved paperwork

Use one handover entry for each unresolved issue. Give the date, the affected product or
location, what the outgoing shift already checked and the role responsible for the next
action. If a decision depends on a delivery slip, say where the original was filed. Keep a
supplier's explanation separate from what staff actually observed at the receiving desk.

The opening supervisor initials the entry after following up. Record an outcome only when
someone has checked it. If a note says that a count is pending, a later reader can report
that the count was requested. They need the signed count or a later entry to report a
figure.
