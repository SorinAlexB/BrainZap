# 10.7 Cloud networking in depth: addressing, private connectivity, hybrid links and troubleshooting

> Track: **Deep** · Time: ~30 min · Prerequisites: [10.1 Cloud fundamentals](../01-cloud-fundamentals/README.md), [1.3 Networking for operators](../../01-foundations/03-networking-for-operators/README.md)
>
> You will be able to: plan address space that will not collide later, follow a packet through route tables, NAT and firewalls, reach cloud services privately, connect many VPCs and an office or data centre, resolve names across them, debug a connection that "just times out" layer by layer, and predict the data-transfer bill before it arrives.

## Why this matters

Chapter 10.1 drew one VPC with public and private subnets. Real estates have dozens: one per environment and team, a shared-services VPC, a link to an office or a data centre, and an acquisition whose network uses the same addresses as yours. Networking mistakes in the cloud are expensive in three ways. Overlapping address ranges cannot be peered or routed, and fixing them means rebuilding networks. Traffic that crosses zones or leaves through a NAT gateway is billed per gigabyte, and a chatty service can cost more in transfer than in compute. And a connection that silently times out wastes hours because nobody checks the layers in order. The ideas are the same in AWS, Azure and Google Cloud; this chapter uses AWS names and gives the others where they differ.

## The essentials

### Address planning

Every VPC gets one or more CIDR blocks from the private ranges (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16). Plan them centrally, before the second VPC exists:

- **Never overlap.** Two networks with the same range cannot be peered or routed to each other, and that includes the office, the data centre, the partner you will connect next year and the default ranges of tools (Docker's 172.17.0.0/16, some VPN clients). Keep a registry (a spreadsheet at first, a cloud IPAM service later) and hand out blocks from it.
- **Size for growth, especially for Kubernetes.** On AWS EKS with the default VPC CNI, every pod takes a VPC address, so a /24 subnet (251 usable addresses; AWS reserves five in every subnet) fills after a few nodes. Give each environment a /16 or a /18 and each subnet per zone at least a /20, or use a secondary range or prefix delegation for pods.
- **IPv6** removes the scarcity: AWS gives a VPC a /56 and each subnet a /64, all globally unique, so there is nothing to overlap. Private subnets use an *egress-only internet gateway* for outbound IPv6 instead of NAT. Dual-stack is the realistic start; many managed services still need IPv4.

### Following a packet: routes, gateways and NAT

Each subnet has a **route table**; the most specific matching route wins (longest prefix). `local` routes inside the VPC always exist. A subnet is *public* only because its default route (0.0.0.0/0) points at an internet gateway; a *private* subnet's default route points at a NAT gateway, or at nothing.

A **NAT gateway** rewrites the source address of outbound connections to its own public address. Three properties matter. It is a zonal resource, so put one in each zone and route each zone's private subnets to their own, or a zone failure takes away everyone's outbound access (and cross-zone traffic costs extra). It is billed per hour and per gigabyte processed, so pulling container images or backups through it adds up; gateway endpoints and pull-through caches avoid that. And it supports about 55,000 simultaneous connections to each unique destination (address, port, protocol) per public address; a service that opens many connections to one API exhausts that and sees connection errors (`ErrorPortAllocation` in its metrics). Add addresses to the gateway or reuse connections.

### Firewalls: security groups, network ACLs and egress control

| | Security group | Network ACL |
| --- | --- | --- |
| Applies to | Network interfaces (instances, load balancers, endpoints) | Whole subnets |
| State | Stateful: replies are allowed automatically | Stateless: return traffic needs its own rule, including ephemeral ports 1024–65535 |
| Rules | Allow only | Allow and deny, evaluated in number order |
| Best use | The main control; reference other groups ("from sg-app") instead of addresses | Coarse guardrails, such as denying a known bad range |

Most teams restrict inbound traffic and leave outbound wide open, which is how malware phones home and how an SSRF bug reaches the instance metadata service. Control egress too: allow only the destinations a workload needs, send the rest through an egress proxy or a managed firewall with domain allowlists (AWS Network Firewall, Azure Firewall, Cloud NGFW), and filter DNS so lookups of unknown domains are logged or blocked (Route 53 Resolver DNS Firewall).

### Reaching cloud services privately

By default, a call from a private subnet to S3 or to the KMS API leaves through the NAT gateway to a public endpoint. Two kinds of **VPC endpoint** keep it inside the provider's network:

- **Gateway endpoints** (S3 and DynamoDB only) are route-table entries. They are free, and they also remove the NAT processing charge for that traffic, so add them to every VPC.
- **Interface endpoints** (AWS PrivateLink) place a network interface with a private address in your subnets for almost any service (ECR, Secrets Manager, STS, SQS, your own services or a vendor's). With private DNS enabled, the service's normal hostname resolves to that address, so code does not change. They cost per hour per zone and per gigabyte.

Endpoint policies and resource policies close the loop: the bucket accepts requests only through your endpoint (`aws:SourceVpce`), and the endpoint allows only your organisation's buckets, which blocks exfiltration to an attacker's bucket through the same endpoint. Azure calls these Private Endpoints and service endpoints; Google Cloud uses Private Google Access and Private Service Connect.

### Connecting VPCs, and the office

```mermaid
flowchart TB
  subgraph onprem[Office or data centre: 192.168.0.0/16]
    DC[Routers and on-premises DNS]:::client
  end
  subgraph hub[Network account]
    TGW{{Transit gateway: route tables per segment}}:::infra
    EGR[Egress VPC: NAT and firewall]:::infra
    RSLV[DNS resolver endpoints, inbound and outbound]:::service
  end
  subgraph spokes[Workload accounts]
    PROD[Prod VPC 10.10.0.0/16]:::service
    STG[Staging VPC 10.20.0.0/16]:::service
    SHR[Shared services VPC 10.0.0.0/16]:::service
  end
  DC <-->|"site-to-site VPN, 2 IPsec tunnels with BGP, or Direct Connect"| TGW
  PROD -->|"attachment"| TGW
  STG -->|"attachment"| TGW
  SHR -->|"attachment"| TGW
  TGW -->|"0.0.0.0/0 to inspection"| EGR
  DC <-->|"forward corp.example and aws.internal zones"| RSLV
  PROD -.->|"prod and staging route tables kept apart"| STG
  DC -.->|"one tunnel down: BGP fails over to the other"| TGW
  STG -.->|"overlapping CIDR: cannot attach, use PrivateLink instead"| OVL[Rebuild or NAT the range]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*A hub-and-spoke network: every VPC and the office attach once to a transit hub, route tables keep environments apart, egress is inspected in one place, and DNS is forwarded both ways.*

- **Peering** connects two VPCs directly, with no hourly charge. It is not transitive: if A peers with B and B with C, A still cannot reach C. Beyond a handful of VPCs the full mesh becomes unmanageable.
- **A transit gateway** (Azure Virtual WAN or a hub VNet, Google Network Connectivity Center or Shared VPC) is a regional router that every VPC and VPN attaches to once. Its route tables segment traffic (production cannot reach staging) and steer outbound traffic through a central egress and inspection VPC. It costs per attachment-hour and per gigabyte.
- **PrivateLink** exposes one service, not a network: the consumer gets an endpoint address in their own VPC, overlapping address ranges do not matter, and nothing else is reachable. It is the right tool for SaaS vendors, for cross-team platform APIs, and for connecting networks that clash.
- **Site-to-site VPN** runs IPsec over the internet. AWS gives each connection two tunnels to different endpoints; configure both, and use BGP so a failed tunnel is routed around automatically. Expect a few hundred megabits to about a gigabit per tunnel and an MTU near 1,400 bytes.
- **Dedicated links** (AWS Direct Connect, Azure ExpressRoute, Google Cloud Interconnect) are private circuits with steady latency and lower per-gigabyte prices, ordered from a provider and live in weeks, not minutes. They are not encrypted by default; add MACsec or a VPN over them where policy requires.
- **People** reach private machines without a public bastion through the provider's session manager (AWS Systems Manager Session Manager, Azure Bastion, Google Identity-Aware Proxy), which authenticates with IAM and logs every session; or with a small WireGuard or Tailscale setup.

**DNS across all of it.** Private hosted zones give internal names to resources in chosen VPCs. Hybrid environments need DNS in both directions: inbound resolver endpoints let on-premises servers resolve cloud names, and outbound endpoints with forwarding rules let VPCs resolve `corp.example` on the office DNS servers. When a name resolves differently inside and outside (split horizon), most "it works from my laptop" mysteries are DNS.

### Troubleshooting a connection

```mermaid
flowchart TD
  S([Client cannot reach service]):::client --> D{"Does the name resolve to the address you expect? dig"}:::note
  D -->|"no or public address"| DF[Fix DNS: private zone association, resolver rules, endpoint private DNS]:::risk
  D -->|"yes"| R{"Is there a route both ways? route tables, transit gateway, BGP"}:::note
  R -->|"no"| RF[Add the route or propagation; check for overlapping ranges]:::risk
  R -->|"yes"| F{"Do security groups and NACLs allow it, including return ports? flow logs show REJECT"}:::note
  F -->|"no"| FF[Fix the rule; NACLs need ephemeral ports]:::risk
  F -->|"yes"| H{"Is the process listening on that address and port? ss -ltnp, host firewall"}:::note
  H -->|"no"| HF[Bind to 0.0.0.0, open the host firewall, start the service]:::risk
  H -->|"yes"| M{"Small requests work, large ones hang?"}:::note
  M -->|"yes"| MF[MTU or PMTU black hole: lower MTU or clamp MSS on the tunnel]:::risk
  M -->|"no"| A[Application layer: TLS, auth, timeouts, rate limits]:::service
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Check the layers in order, from name to route to firewall to process to packet size, and stop at the first one that fails.*

The symptom points at the layer. **Connection refused** means a packet arrived and nothing was listening: the network is fine. **A timeout** means packets are being dropped: a missing route, a security group or NACL, or a host firewall. **Small requests work and large ones hang** means an MTU problem: inside an AWS VPC the MTU can be 9,001 bytes, over a VPN or the internet it is 1,500 or less, and if the ICMP messages that report "too big" are blocked, large packets vanish (a path-MTU black hole). Clamp the TCP MSS on the tunnel or lower the interface MTU.

Two provider tools save the most time. **VPC flow logs** record every accepted and rejected flow per interface (source, destination, ports, action, bytes); a REJECT tells you a security group or NACL dropped it. **Reachability Analyzer** (Azure Network Watcher, Google Connectivity Tests) evaluates the configuration between two endpoints without sending traffic and names the blocking component.

### What it costs

Data transfer is the line item that surprises teams (prices for AWS in us-east-1, as of 2026; check the pricing page for your region):

| Traffic | Roughly |
| --- | --- |
| Within one zone, private addresses | Free |
| Between zones in a region | $0.01 per GB in each direction |
| Through a NAT gateway | $0.045 per GB processed, plus an hourly charge |
| Through a transit gateway | $0.02 per GB, plus per attachment-hour |
| Through an interface endpoint | $0.01 per GB, plus per zone-hour |
| Through a gateway endpoint (S3, DynamoDB) | Free |
| Out to the internet | Tiered, starting near $0.09 per GB after a free allowance |

A service replicating 5 TB a month across zones pays about $100 for it, and the same traffic through a NAT gateway another $225. Keep chatty traffic within a zone where availability allows (topology-aware routing in Kubernetes), put gateway endpoints in every VPC, and pull images through a registry cache or an endpoint instead of the NAT gateway.

## In practice

The endpoints every private subnet should have, in Terraform:

```hcl
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.main.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"                       # free, and keeps S3 traffic off the NAT gateway
  route_table_ids   = aws_route_table.private[*].id
}

resource "aws_vpc_endpoint" "ecr_api" {
  vpc_id              = aws_vpc.main.id
  service_name        = "com.amazonaws.${var.region}.ecr.api"
  vpc_endpoint_type   = "Interface"
  subnet_ids          = aws_subnet.private[*].id      # one network interface per zone
  security_group_ids  = [aws_security_group.endpoints.id]
  private_dns_enabled = true                          # the normal hostname resolves to the private address
}

resource "aws_security_group" "endpoints" {
  name   = "vpc-endpoints"
  vpc_id = aws_vpc.main.id
  ingress {
    from_port       = 443
    to_port         = 443
    protocol        = "tcp"
    security_groups = [aws_security_group.app.id]     # reference the group, not an address range
  }
}
```

Finding what was rejected, with CloudWatch Logs Insights over VPC flow logs:

```text
fields @timestamp, srcAddr, dstAddr, dstPort, action
| filter action = "REJECT" and dstAddr = "10.10.3.25"
| stats count(*) as attempts by srcAddr, dstPort
| sort attempts desc
| limit 20
```

The command sheet for the layers:

```bash
dig +short api.internal.example          # 1. name: private or public address?
ip route get 10.20.4.17                  # 2. which route and interface the host uses
nc -vz -w 3 10.20.4.17 5432              # 3. refused (nothing listening) or timeout (dropped)?
curl -sv --connect-timeout 3 https://10.20.4.17/healthz
mtr -rwc 20 10.20.4.17                   # where along the path the loss starts
ping -M do -s 1372 10.20.4.17            # 4. largest packet that passes without fragmenting
sudo tcpdump -ni any host 10.20.4.17 and port 5432   # what actually arrives and leaves
```

## Production checklist

- [ ] Address ranges come from a central registry; no VPC overlaps another, the office, or a partner network.
- [ ] Subnets are sized for growth, including pod addresses on Kubernetes.
- [ ] Each zone has its own NAT gateway, or private subnets need no internet at all; NAT port allocation errors are alerted on.
- [ ] S3 and DynamoDB gateway endpoints exist in every VPC; interface endpoints cover the services private workloads call.
- [ ] Endpoint and bucket policies restrict which principals and resources can be reached through each endpoint.
- [ ] Security groups reference other groups; outbound traffic is restricted or goes through an egress firewall or proxy, and DNS queries are logged.
- [ ] More than a few VPCs connect through a transit hub with segmented route tables, not a peering mesh.
- [ ] VPNs use both tunnels with BGP, and their failover has been tested.
- [ ] Hybrid DNS resolves both ways, and private zones are associated with every VPC that needs them.
- [ ] Flow logs are on for production VPCs and queryable.
- [ ] Engineers reach private hosts through a session manager or identity-aware proxy, not public SSH.
- [ ] Data-transfer costs are broken down per service and reviewed ([12.6](../../12-operations/06-cost-and-finops/README.md)).

## Common mistakes

- **Overlapping CIDRs.** Every team picked 10.0.0.0/16. Peering and routing are now impossible without renumbering.
- **One NAT gateway for all zones.** A zone failure removes outbound access everywhere, and you pay cross-zone charges on every request.
- **No gateway endpoint for S3.** Every backup and artefact download pays NAT processing per gigabyte.
- **Stateless rules written like stateful ones.** A NACL allows inbound 443 but not the ephemeral return ports, and connections hang.
- **Wide-open egress.** Compromised workloads and SSRF bugs reach anything on the internet.
- **Assuming peering is transitive.** A reaches B, B reaches C, A cannot reach C.
- **Only one VPN tunnel configured.** The provider's routine maintenance on the other endpoint becomes an outage.
- **Treating every timeout as a firewall problem.** Check DNS and routes first, and remember MTU when only large transfers fail.
- **Ignoring cross-zone and NAT charges in design reviews.** They are often a large share of the bill.

## Summary

- Plan non-overlapping address space centrally and size subnets for growth; IPv6 removes scarcity and overlap.
- The most specific route wins; a subnet is public because of its default route. NAT gateways are zonal, billed per gigabyte and limited per destination.
- Security groups are stateful and the main control; NACLs are stateless guardrails; control egress as well as ingress.
- Gateway endpoints (free) and interface endpoints (PrivateLink) keep service traffic private and off the NAT gateway; lock them down with policies.
- Peering is simple and non-transitive; a transit hub scales with segmentation; PrivateLink exposes one service across clashing networks; VPNs need both tunnels and BGP; dedicated links give steady capacity.
- Debug in order: DNS, routes, firewalls, the listening process, MTU. Refused means reachable; timeout means dropped. Flow logs and reachability analysers name the culprit.
- Cross-zone, NAT, transit and internet transfer are billed per gigabyte; design to keep chatty traffic local.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- AWS, [*Building a Scalable and Secure Multi-VPC AWS Network Infrastructure*](https://docs.aws.amazon.com/whitepapers/latest/building-scalable-secure-multi-vpc-network-infrastructure/welcome.html), whitepaper. Hub and spoke, transit gateways, centralised egress and inspection, hybrid DNS.
- Kevin R. Fall and W. Richard Stevens, *TCP/IP Illustrated, Volume 1: The Protocols*, 2nd ed. (Addison-Wesley, 2011). Routing, fragmentation and path MTU, NAT and DNS at the packet level.
- Microsoft, [Hub-spoke network topology in Azure](https://learn.microsoft.com/en-us/azure/architecture/networking/architecture/hub-spoke), Azure Architecture Center. The same design in Azure terms.

### Watch

- AWS re:Invent, *Advanced VPC design and new capabilities for Amazon VPC*, a session repeated each year (NET340 in 2025); the [2022 slides (NET302)](https://d1.awsstatic.com/events/Summits/reinvent2022/NET302_Advanced-VPC-design-and-new-Amazon-VPC-capabilities.pdf) show the reference designs.

### Reference

- [Amazon VPC user guide](https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html), including [VPC flow logs](https://docs.aws.amazon.com/vpc/latest/userguide/flow-logs.html) and [NAT gateways](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-nat-gateway.html).
- [AWS PrivateLink and VPC endpoints](https://docs.aws.amazon.com/vpc/latest/privatelink/what-is-privatelink.html).
- [VPC Reachability Analyzer](https://docs.aws.amazon.com/vpc/latest/reachability/what-is-reachability-analyzer.html).
- [Google Cloud VPC documentation](https://cloud.google.com/vpc/docs/overview) and [Azure Virtual Network documentation](https://learn.microsoft.com/en-us/azure/virtual-network/).
- [Amazon EC2 on-demand pricing: data transfer](https://aws.amazon.com/ec2/pricing/on-demand/#Data_Transfer).
